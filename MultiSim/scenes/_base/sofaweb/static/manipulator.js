// The manipulator (a scene config's `manipulator`): steer an end-effector
// with the mouse, a touchscreen or the keyboard instead of (and in step
// with) its sliders in the Controls panel.
//
//  - Drag (the default): grab the end-effector itself and drag it, over a
//    horizontal plane, or up and down with Shift held (on a touchscreen:
//    the Height button). A small marker shows where the target is.
//  - Axes / Turn: a gizmo at the target pose (three.js' TransformControls):
//    its arrows and planes move the target, its rings turn it. Grabbing the
//    end-effector away from the gizmo's handles still drags it.
//  - Double-click (double-tap) a spot in the scene: the end-effector goes
//    above it, at its current height.
//  - A tall height slider at the side of the view, a Grip button, "Point
//    down" (no roll or pitch) and the keyboard: arrows / WASD move over the
//    floor (as seen from the camera), R / F up and down, Q / E turn about
//    the vertical, Space grips or lets go.
//  - `frame`: the target is relative to a moving frame (e.g. a mobile
//    robot's platform), whose x, y and yaw come from the scene's scalars.
//  - `drive`: a joystick (and the arrow keys) for a vehicle's forward and
//    sideways speeds (omniwheels; without `sideways` the joystick turns it),
//    and turn buttons (keys , and .): deadman sliders, sent again while held,
//    zero when let go.
//  - `reach`: a scalar that is 0 while the target can't be reached (the
//    marker turns red; -1: the arm would hit itself or its cart there). Grabbing the end-effector then first puts the target
//    where the end-effector is (the scene's scalars of the same names as the
//    position and rotation controls: its actual pose), so dragging moves it
//    at once instead of the far-away target.
//  - Home (key H): the target back to its controls' defaults; with `home`
//    (a button control) the scene does it itself (e.g. an arm going back to
//    its start configuration in joint space, whatever pose it's stuck in).
//  - A 3Dconnexion SpaceMouse (WebHID: Chrome, Edge), connected with its
//    button in the toolbar: pushing, pulling and lifting the cap move the
//    target (as seen from the camera, at a speed proportional to how far),
//    tilting tilts it, twisting turns it; the left button grips or lets go,
//    the right one switches to driving the vehicle (`drive`) and back, or
//    (without a vehicle) goes home; or (its settings) left opens and right
//    closes a step, held on, all the way, both together switch. Only in the
//    page that has the focus.
//  - A grip slider: how far closed (rigid jaws, `grip.gap`: their gap; else
//    the grip pressure).
//  - `pick`: one click (or tap) on a model it names (e.g. a grocery item)
//    sends the clicked point to its x, y, z controls and presses its `go`
//    button (the scene acts on what's there, e.g. stocks the item); a
//    double-click still means "go there".
//
// The target is a set of the scene's slider controls (positions in control
// units, x `scale` = scene units; roll, pitch, yaw in degrees, R = Rz Ry Rx);
// every change goes to the server as one batch, and the status messages
// bring back where the owner has put them (watchers see no gizmo).

import * as THREE from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { createSpaceMouse, spaceMouseSupported } from "./spacemouse.js";

const DEG = Math.PI / 180;
const STATUS_HOLD_MS = 900; // a key just sent ignores the (older) status values for this long

export function createManipulator(ctx, spec, controlSpecs) {
	const byKey = new Map(controlSpecs.map((c) => [c.key, c]));
	const posKeys = spec.position || [];
	const rotKeys = spec.rotation || [];
	const scale = spec.scale ?? 1;
	const grip = spec.grip && byKey.has(spec.grip.key) ? spec.grip : null;
	const grabRe = spec.models ? new RegExp(spec.models) : null;
	const coarse = window.matchMedia("(pointer: coarse)").matches;
	const values = {};
	for (const key of [...posKeys, ...rotKeys, ...(grip ? [grip.key] : [])]) {
		const c = byKey.get(key);
		values[key] = c ? Number(c.default ?? c.min ?? 0) : 0;
	}
	const sentAt = new Map(); // key -> time of the last send
	let usable = false;
	let mode = "drag"; // or "translate" / "rotate" (the gizmo)
	let heightDrag = false; // the Height button: dragging the end-effector moves it up and down

	// -- the target and the gizmo ---------------------------------------------
	// The frame the target is given in (the world, or a moving platform), and the target in it.
	const frameObj = new THREE.Object3D();
	ctx.scene.add(frameObj);
	const proxy = new THREE.Object3D();
	frameObj.add(proxy);
	const frameSpec = spec.frame || null;
	const driveSpec = spec.drive && byKey.has(spec.drive.forward) && byKey.has(spec.drive.turn) ? spec.drive : null;
	const sideways = driveSpec && byKey.has(driveSpec.sideways) ? driveSpec.sideways : null;
	const gizmo = new TransformControls(ctx.camera(), ctx.renderer.domElement);
	gizmo.setSize(coarse ? 1.35 : 0.9);
	gizmo.setSpace("world");
	gizmo.attach(proxy);
	ctx.scene.add(gizmo);
	// Where the target is (the end-effector lags behind it while it moves): a small sphere, drawn over everything.
	const marker = new THREE.Mesh(
		new THREE.SphereGeometry(1, 16, 12),
		new THREE.MeshBasicMaterial({ color: 0xff8a1f, depthTest: false, transparent: true, opacity: 0.85 }),
		// (red while the target is out of reach: `reach`)
	);
	marker.renderOrder = 999;
	marker.scale.setScalar(spec.markerRadius ?? 0.008);
	proxy.add(marker);
	gizmo.addEventListener("dragging-changed", (event) => {
		const orbit = ctx.orbit();
		if (orbit) orbit.enabled = !event.value;
		if (!event.value) placeProxy(); // back to the (clamped) values
	});
	gizmo.addEventListener("objectChange", () => {
		if (!gizmo.dragging) return;
		if (mode === "translate") {
			setValues(Object.fromEntries(posKeys.map((k, i) => [k, proxy.position.getComponent(i) / scale])));
		} else if (rotKeys.length === 3) {
			const e = new THREE.Euler().setFromQuaternion(proxy.quaternion, "ZYX");
			setValues({ [rotKeys[0]]: e.x / DEG, [rotKeys[1]]: e.y / DEG, [rotKeys[2]]: e.z / DEG }, false);
		}
	});

	function clampValue(key, value) {
		const c = byKey.get(key);
		if (!c) return value;
		return Math.min(Math.max(value, Number(c.min)), Number(c.max));
	}

	// The moving frame's pose, from the scene's scalars (positions x `frame.scale`, yaw in degrees).
	function placeFrame() {
		if (!frameSpec) return;
		const sc = ctx.scalars() || {};
		const x = Number(sc[frameSpec.x]), y = Number(sc[frameSpec.y]), yaw = Number(sc[frameSpec.yaw]);
		if (![x, y, yaw].every(Number.isFinite)) return;
		const k = frameSpec.scale ?? scale;
		frameObj.position.set(x * k, y * k, 0);
		frameObj.rotation.set(0, 0, yaw * DEG);
		frameObj.updateMatrixWorld(true);
	}

	function placeProxy() {
		if (posKeys.length === 3) proxy.position.set(...posKeys.map((k) => values[k] * scale));
		if (rotKeys.length === 3) {
			proxy.quaternion.setFromEuler(new THREE.Euler(values[rotKeys[0]] * DEG, values[rotKeys[1]] * DEG, values[rotKeys[2]] * DEG, "ZYX"));
		}
		proxy.updateMatrixWorld();
	}

	// -- sending: one batch in flight, the latest values queued behind it ------
	let inFlight = false;
	let pending = null;
	function send(changes) {
		const now = performance.now();
		for (const key of Object.keys(changes)) sentAt.set(key, now);
		if (inFlight) {
			pending = { ...(pending || {}), ...changes };
			return;
		}
		inFlight = true;
		ctx.post(changes).finally(() => {
			inFlight = false;
			if (pending) {
				const next = pending;
				pending = null;
				send(next);
			}
		});
	}

	function setValues(changes, moveProxy = true) {
		const out = {};
		for (const [key, value] of Object.entries(changes)) {
			if (!Number.isFinite(value) || !(key in values)) continue;
			const v = clampValue(key, value);
			if (Math.abs(v - values[key]) < 1e-9) continue;
			values[key] = out[key] = v;
			ctx.show(key, v);
		}
		if (!Object.keys(out).length) return;
		if (moveProxy && !gizmo.dragging) placeProxy();
		send(out);
		updateBar();
	}

	// -- the toolbar, the hint and the height slider ---------------------------
	const bar = document.createElement("div");
	bar.id = "manip-bar";
	bar.className = "panel owner-only hidden";
	const button = (text, title, onClick, cls = "secondary") => {
		const b = document.createElement("button");
		Object.assign(b, { type: "button", className: `manip-btn ${cls}`, textContent: text, title });
		b.addEventListener("click", onClick);
		bar.appendChild(b);
		return b;
	};
	const dragBtn = button("Drag", "Grab the gripper and drag it (Shift or ↕ Height: up and down). Keyboard: T switches modes.", () => setMode("drag"));
	const moveBtn = button("✥ Axes", "A gizmo: its arrows and squares move the gripper along an axis or in a plane. Keyboard: T switches modes.", () => setMode("translate"));
	const turnBtn = rotKeys.length === 3 ? button("⟳ Turn", "A gizmo: its rings turn the gripper. Keyboard: T switches modes.", () => setMode("rotate")) : null;
	const spaceBtn = button("World axes", "The gizmo's axes: the world's, or the gripper's own", () => {
		gizmo.setSpace(gizmo.space === "world" ? "local" : "world");
		updateBar();
	});
	const heightBtn = button("↕ Height", "Dragging the gripper moves it up and down instead of over the floor (with a mouse: hold Shift)", () => {
		heightDrag = !heightDrag;
		updateBar();
	});
	const levelBtn = rotKeys.length === 3 ? button("⤓ Point down", spec.levelTitle || "No roll or pitch: the gripper points straight down (keeps its yaw)", () => {
		setValues({ [rotKeys[0]]: 0, [rotKeys[1]]: 0 });
	}) : null;
	const homeKey = spec.home && byKey.get(spec.home)?.type === "button" ? spec.home : null;
	const homeBtn = button("⌂ Home", spec.homeTitle || "Back to the start pose (keyboard: H)", goHome);
	const gripBtn = grip ? button(grip.label || "Grip", "Close the fingers / let go (keyboard: Space)", toggleGrip, "") : null;
	// The grip slider: how far closed. Rigid jaws (`grip.gap`, while the scene's scalar `grip.gapMax` is above 0):
	// the gap they're driven to (closed further than an item, they squeeze it, harder the further); otherwise the
	// grip pressure. "Closure": 0 open .. 1 closed (the jaws touching, or the Grip button's pressure).
	const gapKey = grip?.gap && byKey.has(grip.gap) ? grip.gap : null;
	if (gapKey) values[gapKey] = Number(byKey.get(gapKey).default ?? 0);
	const gripFull = grip ? Number(grip.on) : 1;
	const pressureMax = grip ? Number(byKey.get(grip.key)?.max ?? grip.on) : 1;
	function jawSpan() { // the widest gap (0: no jaws)
		if (!gapKey) return 0;
		const v = Number((ctx.scalars() || {})[grip.gapMax]);
		return Number.isFinite(v) && v > 0 ? v : 0;
	}
	function closure() {
		const span = jawSpan();
		if (span) return gripOn() ? 1 : 1 - Math.min(values[gapKey], span) / span;
		return values[grip.key] / gripFull;
	}
	function setClosure(c) {
		const span = jawSpan();
		if (span) {
			c = Math.min(Math.max(c, 0), 1);
			const changes = { [gapKey]: (1 - c) * span };
			if (gripOn()) changes[grip.key] = Number(grip.off ?? 0); // (the gap, not the force)
			setValues(changes);
		} else {
			setValues({ [grip.key]: Math.min(Math.max(c * gripFull, 0), pressureMax) });
		}
	}
	const sliderTop = () => (jawSpan() ? 1 : pressureMax / gripFull);
	let gripSlider = null, gripLabel = null;
	if (grip) {
		const wrap = document.createElement("label");
		wrap.className = "manip-grip";
		gripLabel = document.createElement("span");
		gripSlider = document.createElement("input");
		Object.assign(gripSlider, { type: "range", min: 0, max: 1000, step: 1 });
		gripSlider.setAttribute("aria-label", "How far the gripper is closed");
		gripSlider.addEventListener("input", () => setClosure((Number(gripSlider.value) / 1000) * sliderTop()));
		wrap.append(gripLabel, gripSlider);
		bar.appendChild(wrap);
	}

	// The SpaceMouse: connect (the browser's device chooser); its button then shows its settings: what it steers
	// (the gripper, or the vehicle) and what its two buttons do. It acts only while this browser tab has the focus
	// (the viewer is in a frame: the whole page's), not in a tab in the background.
	const pageFocused = () => {
		try {
			return document.visibilityState === "visible" && (window.top?.document?.hasFocus() ?? document.hasFocus());
		} catch {
			return document.hasFocus();
		}
	};
	const SCHEMES = {
		toggle: ["Grip / let go and switch", `Left: grip or let go. Right: ${driveSpec ? "switch between the gripper and driving" : "home"}.`],
		gradual: ["Open / close gradually", `Left: open a little, right: close a little (jaws: their gap; fingers and cups: the pressure); hold one to keep going, all the way. Both together: ${driveSpec ? "switch between the gripper and driving" : "home"}.`],
	};
	let smScheme = "toggle";
	try {
		smScheme = SCHEMES[localStorage.getItem("sofaweb:spaceMouseButtons")] ? localStorage.getItem("sofaweb:spaceMouseButtons") : "toggle";
	} catch {}
	let smDrive = false; // driving the vehicle instead of moving the gripper
	let smRamp = null; // a button held (gradual): { button, dir, since }
	const smOther = () => {
		if (driveSpec) smDrive = !smDrive;
		else goHome();
	};
	const space = spaceMouseSupported() ? createSpaceMouse({
		onButton: (b, down, all) => {
			if (!down) {
				if (smRamp?.button === b) smRamp = null;
				return;
			}
			if (!usable || !pageFocused() || b > 1) return;
			if (smScheme === "gradual" && grip) {
				if ((all & 3) === 3) {
					smRamp = null;
					smOther();
				} else {
					const dir = b === 1 ? 1 : -1;
					setClosure(Math.min(Math.max(closure() + 0.1 * dir, 0), Math.max(1, closure())));
					smRamp = { button: b, dir, since: performance.now() };
				}
			} else if (b === 0) toggleGrip();
			else smOther();
			updateBar();
		},
		onChange: () => updateBar(),
	}) : null;
	let smPanel = null;
	const smBtn = space ? button("SpaceMouse", "", async () => {
		if (!space.connected) {
			try {
				await space.connect();
			} catch (err) {
				console.warn("SpaceMouse:", err);
			}
		} else {
			smPanel.classList.toggle("hidden");
		}
		updateBar();
	}) : null;
	let smModeBtns = [];
	let smNote = null;
	if (space) {
		smPanel = document.createElement("div");
		smPanel.id = "manip-sm";
		smPanel.className = "panel owner-only hidden";
		const title = document.createElement("b");
		title.textContent = "SpaceMouse";
		smPanel.appendChild(title);
		if (driveSpec) {
			const modes = document.createElement("div");
			modes.className = "manip-sm-row";
			modes.append("Steers: ");
			for (const [label, drive] of [["the gripper", false], ["the robot (driving)", true]]) {
				const b = document.createElement("button");
				Object.assign(b, { type: "button", className: "secondary manip-btn", textContent: label });
				b.addEventListener("click", () => {
					smDrive = drive;
					updateBar();
				});
				modes.appendChild(b);
				smModeBtns.push([b, drive]);
			}
			smPanel.appendChild(modes);
		}
		const row2 = document.createElement("label");
		row2.className = "manip-sm-row";
		row2.append("Buttons: ");
		const sel = document.createElement("select");
		for (const [key, [label]] of Object.entries(SCHEMES)) sel.add(new Option(label, key));
		sel.value = smScheme;
		sel.addEventListener("change", () => {
			smScheme = sel.value;
			smRamp = null;
			try {
				localStorage.setItem("sofaweb:spaceMouseButtons", smScheme);
			} catch {}
			updateBar();
		});
		row2.appendChild(sel);
		smPanel.appendChild(row2);
		smNote = document.createElement("div");
		smNote.className = "manip-sm-note";
		smPanel.appendChild(smNote);
	}
	space?.reconnect();
	// The scene's own buttons (button controls, e.g. a repair): one press each.
	const gated = []; // (buttons whose control has `enabled_when`: grayed out unless the running parameters fit)
	for (const b of spec.buttons || []) {
		if (byKey.get(b.key)?.type !== "button") continue;
		const el = button(b.label || byKey.get(b.key).label, b.title || byKey.get(b.key).description || "", () => {
			ctx.post({ [b.key]: null });
			el.classList.add("active");
			setTimeout(() => el.classList.remove("active"), 200);
		});
		const c = byKey.get(b.key);
		if (c.enabled_when) gated.push({ el, c, title: el.title });
	}
	function updateGated() {
		const params = ctx.params ? ctx.params() || {} : {};
		for (const g of gated) {
			const ok = Object.entries(g.c.enabled_when).every(([key, values]) => !(key in params) || values.map(String).includes(String(params[key])));
			if (g.el.disabled !== (!ok || ctx.isViewer)) g.el.disabled = !ok || ctx.isViewer;
			g.el.title = ok ? g.title : g.c.disabled_note || "No effect with the current parameters";
		}
	}
	const reachNote = document.createElement("span");
	reachNote.className = "manip-reach hidden";
	reachNote.textContent = "Out of reach";
	reachNote.title = "The arm can't reach the target: the gripper waits where it got to (the red dot is the target). Drag the gripper to go on from where it is, or press Home.";
	bar.appendChild(reachNote);
	const helpBtn = button("?", "How to steer the gripper", () => hint.classList.toggle("hidden"));
	helpBtn.classList.add("manip-help");
	const hint = document.createElement("div");
	hint.id = "manip-hint";
	hint.className = "panel owner-only hidden";
	hint.innerHTML = coarse
		? "<b>Drag the gripper</b> with a finger to move it over the floor; with <b>↕ Height</b> on, up and down (or use the slider on the left). <b>Double-tap</b> a spot: the gripper goes above it. <b>✥ Axes</b> and <b>⟳ Turn</b> show a gizmo: drag its arrows to move along an axis, its rings to turn. Drag anywhere else to turn the view, pinch to zoom. The orange dot is where the gripper is heading."
		: "<b>Drag the gripper</b> to move it over the floor, <b>Shift-drag</b> to move it up and down. <b>Double-click</b> a spot: the gripper goes above it. <b>✥ Axes</b> and <b>⟳ Turn</b> show a gizmo: its arrows and squares move it, its rings turn it. Keys: <b>arrows / WASD</b> move (as seen from the camera), <b>R / F</b> up / down, <b>Q / E</b> turn, <b>Space</b> grip, <b>T</b> next mode, <b>H</b> home. The orange dot is where the gripper is heading.";
	const height = document.createElement("div");
	height.id = "manip-height";
	height.className = "panel owner-only hidden";
	const zControl = byKey.get(posKeys[2]);
	const heightInput = document.createElement("input");
	Object.assign(heightInput, { type: "range", min: zControl?.min ?? 0, max: zControl?.max ?? 1, step: zControl?.step ?? "any", title: "Height of the gripper" });
	heightInput.setAttribute("aria-label", "Height");
	const heightLabel = document.createElement("span");
	heightInput.addEventListener("input", () => setValues({ [posKeys[2]]: Number(heightInput.value) }));
	height.append(heightLabel, heightInput);
	if (driveSpec) {
		const how = driveSpec.hint || (sideways ? "up / down forward and back, left / right sideways; ⟲ ⟳ turn it" : "up / down forward and back, left / right turn");
		hint.innerHTML += coarse
			? ` <b>Drive</b> the robot with the joystick on the left: ${how}.`
			: ` <b>Drive</b> the robot with the joystick on the left (${how}), or the <b>arrow keys</b>${sideways ? " and <b>, .</b> to turn" : ""} (then WASD moves the gripper).`;
	}
	if (space && !coarse) hint.innerHTML += " A <b>SpaceMouse</b> works too (Chrome, Edge): connect it with its button in this bar.";
	const pickSpec = spec.pick && spec.pick.models && byKey.has(spec.pick.go) ? spec.pick : null;
	if (pickSpec?.title) hint.innerHTML += ` ${pickSpec.title}`;
	const row = document.createElement("div");
	row.id = "manip-row";
	row.append(bar, hint, ...(smPanel ? [smPanel] : []));
	ctx.mount(row, height);
	// The drive joystick: a pad with a knob; its offset is the forward speed (up) and the turn rate (left).
	let pad = null;
	let padKnob = null;
	let padOffset = null; // [x, y] in -1..1 while held
	let turnHeld = 0; // the turn buttons: +1 left, -1 right
	if (driveSpec) {
		pad = document.createElement("div");
		pad.id = "manip-drive";
		pad.className = "panel owner-only hidden";
		pad.title = sideways
			? "Drive the robot: up / down forward and back, left / right sideways (keyboard: the arrow keys)"
			: "Drive the robot: up / down forward and back, left / right turn (keyboard: the arrow keys)";
		const base = document.createElement("div");
		base.className = "manip-pad";
		padKnob = document.createElement("div");
		padKnob.className = "manip-knob";
		base.appendChild(padKnob);
		const label = document.createElement("span");
		label.textContent = "Drive";
		pad.append(label, base);
		if (sideways) {
			const turns = document.createElement("div");
			turns.className = "manip-turns";
			for (const [text, dir, title] of [["⟲", 1, "Turn left (keyboard: ,)"], ["⟳", -1, "Turn right (keyboard: .)"]]) {
				const b = document.createElement("button");
				Object.assign(b, { type: "button", className: "secondary manip-turn", textContent: text, title });
				b.addEventListener("pointerdown", (event) => {
					b.setPointerCapture(event.pointerId);
					turnHeld = dir;
					b.classList.add("active");
				});
				for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
					b.addEventListener(type, () => {
						if (turnHeld === dir) turnHeld = 0;
						b.classList.remove("active");
					});
				}
				b.addEventListener("contextmenu", (event) => event.preventDefault());
				turns.appendChild(b);
			}
			pad.appendChild(turns);
		}
		const moveKnob = (event) => {
			const r = base.getBoundingClientRect();
			let x = (event.clientX - (r.left + r.width / 2)) / (r.width / 2);
			let y = (event.clientY - (r.top + r.height / 2)) / (r.height / 2);
			const n = Math.hypot(x, y);
			if (n > 1) [x, y] = [x / n, y / n];
			padOffset = [x, y];
			padKnob.style.transform = `translate(${x * r.width * 0.36}px, ${y * r.height * 0.36}px)`;
		};
		const release = () => {
			padOffset = null;
			padKnob.style.transform = "";
		};
		base.addEventListener("pointerdown", (event) => {
			if (!usable) return;
			base.setPointerCapture(event.pointerId);
			moveKnob(event);
			event.preventDefault();
		});
		base.addEventListener("pointermove", (event) => base.hasPointerCapture(event.pointerId) && moveKnob(event));
		for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) base.addEventListener(type, release);
		ctx.mount(null, pad);
	}

	function setMode(m) {
		mode = m;
		if (m !== "drag") gizmo.setMode(m);
		showGizmo();
		updateBar();
	}

	function showGizmo() {
		gizmo.visible = gizmo.enabled = usable && mode !== "drag";
		marker.visible = usable;
	}

	// Home: the position and rotation controls' defaults. A scene with its own home button moves there itself
	// and reports the new targets in its status (its control sync).
	function goHome() {
		if (!usable) return;
		const defaults = {};
		for (const key of [...posKeys, ...rotKeys]) {
			const c = byKey.get(key);
			if (c) defaults[key] = clampValue(key, Number(c.default ?? 0));
		}
		if (!homeKey) {
			setValues(defaults);
			return;
		}
		// (the scene's home can differ from the defaults, e.g. raised with the arm: its status brings the targets)
		sentAt.clear();
		pending = null;
		ctx.post({ [homeKey]: null });
		homeBtn.classList.add("active");
		setTimeout(() => homeBtn.classList.remove("active"), 200);
	}

	function outOfReach() {
		if (!spec.reach) return false;
		const r = Number((ctx.scalars() || {})[spec.reach]);
		return Number.isFinite(r) && r < 0.5;
	}

	// The target to where the end-effector actually is (its pose in the scene's scalars), e.g. when it's stuck
	// short of an unreachable target.
	function targetToActual() {
		const sc = ctx.scalars() || {};
		const changes = {};
		for (const key of [...posKeys, ...rotKeys]) if (Number.isFinite(Number(sc[key]))) changes[key] = Number(sc[key]);
		setValues(changes);
	}

	function gripOn() {
		return grip && values[grip.key] > (Number(grip.on) + Number(grip.off ?? 0)) / 2;
	}

	function toggleGrip() {
		if (grip) setValues({ [grip.key]: gripOn() ? Number(grip.off ?? 0) : Number(grip.on) });
	}

	function updateBar() {
		dragBtn.classList.toggle("active", mode === "drag");
		moveBtn.classList.toggle("active", mode === "translate");
		turnBtn?.classList.toggle("active", mode === "rotate");
		spaceBtn.textContent = gizmo.space === "world" ? "World axes" : "Gripper axes";
		heightBtn.classList.toggle("active", heightDrag);
		if (smBtn) {
			smBtn.textContent = !space.connected ? "Connect SpaceMouse" : `SpaceMouse${driveSpec ? (smDrive ? ": driving" : ": gripper") : ""} ▾`;
			smBtn.classList.toggle("active", space.connected);
			smBtn.title = !space.connected
				? "Steer with a 3Dconnexion SpaceMouse (USB or Bluetooth; Chrome or Edge): pick it in the browser's list once, it reconnects by itself after that."
				: `${space.name}: push, pull and lift the cap to move the gripper (as seen from the camera), tilt it to tilt, twist it to turn. Click for its settings (what it steers, what its buttons do).`;
			if (!space.connected) smPanel.classList.add("hidden");
			for (const [b, drive] of smModeBtns) b.classList.toggle("active", smDrive === drive);
			smNote.textContent = (smDrive ? "Push to drive, twist to turn. " : "Push, pull, lift: move; tilt: tilt; twist: turn. ") + SCHEMES[smScheme][1];
		}
		if (gripSlider) {
			const span = jawSpan();
			if (document.activeElement !== gripSlider) gripSlider.value = String(Math.round((closure() / sliderTop()) * 1000));
			const unit = byKey.get(grip.key)?.unit || "";
			gripLabel.textContent = span
				? gripOn() ? "Jaws: squeezing" : `Jaws ${Math.round(Math.min(values[gapKey], span))} mm`
				: `Grip ${Math.round(values[grip.key])}${unit ? " " + unit : ""}`;
			gripSlider.parentElement.title = span
				? "How far the jaws are closed: their gap. Closed further than the item between them, they squeeze it, harder the further."
				: "How far the gripper is closed: its grip pressure (the Grip button: " + gripFull + (unit ? " " + unit : "") + ").";
		}
		if (gripBtn) {
			gripBtn.textContent = gripOn() ? grip.releaseLabel || "Let go" : grip.label || "Grip";
			gripBtn.classList.toggle("gripping", !!gripOn());
		}
		if (zControl && document.activeElement !== heightInput) heightInput.value = values[posKeys[2]];
		if (zControl) heightLabel.textContent = `${Math.round(values[posKeys[2]])}${zControl.unit ? " " + zControl.unit : ""}`;
	}

	// -- grabbing the end-effector, double-click / double-tap -----------------
	const raycaster = new THREE.Raycaster();
	const ndc = new THREE.Vector2();
	const dom = ctx.renderer.domElement;
	const host = dom.parentElement;

	function toNdc(event) {
		const r = dom.getBoundingClientRect();
		ndc.set(((event.clientX - r.left) / r.width) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
		raycaster.setFromCamera(ndc, ctx.camera());
	}

	function meshes(grabbable) {
		const out = [];
		for (const entry of ctx.models.values()) {
			const obj = entry.object;
			if (!obj?.isMesh || !obj.visible || !entry.info?.name) continue;
			if (grabRe && grabRe.test(entry.info.name) === grabbable) out.push(obj);
		}
		return out;
	}

	function overGizmo() {
		if (!gizmo.visible) return false;
		gizmo.pointerHover({ x: ndc.x, y: ndc.y, button: 0 });
		return gizmo.axis !== null;
	}

	let drag = null; // { pointerId, plane, offset, vertical }
	const hit = new THREE.Vector3();

	host.addEventListener("pointerdown", (event) => {
		if (!usable || drag || (event.pointerType === "mouse" && event.button !== 0)) return;
		toNdc(event);
		if (overGizmo()) return; // the gizmo's own drag
		const found = raycaster.intersectObjects(meshes(true), false)[0];
		if (!found) return;
		// Stuck short of an unreachable target: go on from where the end-effector is, not from the far target.
		if (outOfReach()) targetToActual();
		const target = proxy.getWorldPosition(new THREE.Vector3());
		event.stopPropagation(); // not a camera move
		event.preventDefault();
		const orbit = ctx.orbit();
		if (orbit) orbit.enabled = false;
		const vertical = heightDrag || event.shiftKey;
		let normal;
		if (vertical) {
			normal = ctx.camera().getWorldDirection(new THREE.Vector3()).setZ(0);
			if (normal.lengthSq() < 1e-6) normal.set(0, 1, 0);
			normal.normalize();
		} else {
			normal = new THREE.Vector3(0, 0, 1);
		}
		const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, found.point);
		drag = { pointerId: event.pointerId, plane, offset: target.sub(found.point), vertical };
		host.setPointerCapture(event.pointerId);
		host.classList.add("manip-grabbing");
	}, true);

	host.addEventListener("pointermove", (event) => {
		if (drag && event.pointerId === drag.pointerId) {
			toNdc(event);
			if (!raycaster.ray.intersectPlane(drag.plane, hit)) return;
			const p = frameObj.worldToLocal(hit.add(drag.offset));
			if (drag.vertical) setValues({ [posKeys[2]]: p.z / scale });
			else setValues({ [posKeys[0]]: p.x / scale, [posKeys[1]]: p.y / scale });
			return;
		}
		if (event.pointerType === "mouse" && usable && !event.buttons) hoverSoon(event);
	});

	function endDrag(event) {
		if (!drag || event.pointerId !== drag.pointerId) return;
		drag = null;
		host.classList.remove("manip-grabbing");
		const orbit = ctx.orbit();
		if (orbit) orbit.enabled = true;
	}
	host.addEventListener("pointerup", endDrag);
	host.addEventListener("pointercancel", endDrag);

	// The cursor shows what a press would grab (checked once per frame at most).
	let hoverEvent = null;
	function hoverSoon(event) {
		if (!hoverEvent) requestAnimationFrame(() => {
			const e = hoverEvent;
			hoverEvent = null;
			if (!e || drag) return;
			toNdc(e);
			const over = !overGizmo() && raycaster.intersectObjects(meshes(true), false).length > 0;
			host.classList.toggle("manip-grab", over);
			host.classList.toggle("manip-pick", !over && !!pickable(e));
		});
		hoverEvent = event;
	}

	function goTo(event) {
		toNdc(event);
		const found = raycaster.intersectObjects(meshes(false), false)[0];
		if (!found) return;
		const p = frameObj.worldToLocal(found.point.clone());
		setValues({ [posKeys[0]]: p.x / scale, [posKeys[1]]: p.y / scale });
	}
	dom.addEventListener("dblclick", (event) => {
		cancelPick();
		if (usable && event.pointerType !== "touch") goTo(event);
	});

	// One click on a model `pick` names (a short press that didn't move: not a
	// drag of the view), sent unless a second click follows (a double-click).
	const pickRe = pickSpec ? new RegExp(pickSpec.models) : null;
	let press = null;
	let pickTimer = null;
	function pickable(event) {
		if (!pickRe) return null;
		toNdc(event);
		const found = raycaster.intersectObjects(meshes(false), false)[0];
		if (!found) return null;
		const entry = [...ctx.models.values()].find((e) => e.object === found.object);
		return entry && pickRe.test(entry.info.name) ? found.point.clone() : null;
	}
	function cancelPick() {
		clearTimeout(pickTimer);
		pickTimer = null;
	}
	host.addEventListener("pointerdown", (event) => {
		if (!event.isPrimary || (event.pointerType === "mouse" && event.button !== 0)) return;
		if (pickTimer) cancelPick(); // a second click: a double-click, not a pick
		press = { x: event.clientX, y: event.clientY, t: performance.now() };
	}, true);
	host.addEventListener("pointerup", (event) => {
		if (!pickRe || !press || !usable || !event.isPrimary) return;
		const short = performance.now() - press.t < 350 && Math.hypot(event.clientX - press.x, event.clientY - press.y) < 6;
		press = null;
		if (!short || drag) return;
		const point = pickable(event);
		if (!point) return;
		pickTimer = setTimeout(() => {
			pickTimer = null;
			ctx.post({ [pickSpec.x]: point.x / scale, [pickSpec.y]: point.y / scale, [pickSpec.z]: point.z / scale, [pickSpec.go]: null });
		}, 320);
	});
	// Double-tap: two short taps close together (touch browsers don't all send dblclick).
	let tap = null;
	let lastTap = null;
	host.addEventListener("pointerdown", (event) => {
		if (event.pointerType !== "touch") return;
		tap = event.isPrimary ? { x: event.clientX, y: event.clientY, t: performance.now() } : null;
	}, true);
	host.addEventListener("pointerup", (event) => {
		if (event.pointerType !== "touch" || !tap || !usable) return;
		const now = performance.now();
		const short = now - tap.t < 280 && Math.hypot(event.clientX - tap.x, event.clientY - tap.y) < 12;
		if (short && lastTap && now - lastTap.t < 380 && Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < 40) {
			lastTap = null;
			goTo(event);
		} else {
			lastTap = short ? { x: event.clientX, y: event.clientY, t: now } : null;
		}
		tap = null;
	});

	// -- the keyboard -----------------------------------------------------------
	const held = new Set();
	// With a drive, the arrow keys drive and WASD moves the gripper.
	const DRIVE_KEYS = new Set(driveSpec ? ["arrowup", "arrowdown", "arrowleft", "arrowright", ...(sideways ? [",", "."] : [])] : []);
	const JOG_KEYS = new Set(["arrowup", "arrowdown", "arrowleft", "arrowright", "w", "a", "s", "d", "r", "f", "q", "e", "pageup", "pagedown"].filter((k) => !DRIVE_KEYS.has(k)));
	const typing = (el) => el && (el.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName));
	window.addEventListener("keydown", (event) => {
		if (!usable || typing(event.target) || event.ctrlKey || event.metaKey || event.altKey) return;
		const key = event.key.toLowerCase();
		if (JOG_KEYS.has(key) || DRIVE_KEYS.has(key)) {
			held.add(key);
			event.preventDefault();
		} else if (key === " " && grip && !event.repeat) {
			toggleGrip();
			event.preventDefault();
		} else if (key === "h" && !event.repeat) {
			goHome();
		} else if (key === "t" && !event.repeat) {
			const modes = ["drag", "translate", ...(turnBtn ? ["rotate"] : [])];
			setMode(modes[(modes.indexOf(mode) + 1) % modes.length]);
		}
	});
	window.addEventListener("keyup", (event) => held.delete(event.key.toLowerCase()));
	window.addEventListener("blur", () => held.clear());

	let lastTick = performance.now();
	let jogging = false; // (keys or the SpaceMouse moving the target)
	const forward = new THREE.Vector3();
	const right = new THREE.Vector3();
	function tick() {
		const now = performance.now();
		const dt = Math.min((now - lastTick) / 1000, 0.1);
		lastTick = now;
		drive(now);
		if (smRamp && usable && now - smRamp.since > 350) { // (a button held: on, all the way)
			const c = closure();
			const top = smRamp.dir > 0 ? Math.max(1, c) : 0;
			setClosure(smRamp.dir > 0 ? Math.min(c + 1.2 * dt, top) : Math.max(c - 1.2 * dt, 0));
		}
		const sm = usable && !smDrive && pageFocused() ? space?.state() : null;
		if (!usable || (!sm && ![...held].some((k) => JOG_KEYS.has(k))) || posKeys.length !== 3) {
			jogging = false;
			return;
		}
		// Starting to move while the target is out of reach (the red dot, the gripper waiting short of it): from
		// where the gripper is, as grabbing it does, not from the far target.
		if (!jogging && outOfReach()) targetToActual();
		jogging = true;
		const has = (...keys) => keys.some((k) => held.has(k) && JOG_KEYS.has(k));
		const speed = spec.jogSpeed ?? 150; // control units per second
		const camera = ctx.camera();
		camera.getWorldDirection(forward).setZ(0);
		if (forward.lengthSq() < 1e-8) forward.set(0, 1, 0).applyQuaternion(camera.quaternion).setZ(0);
		forward.normalize();
		right.set(forward.y, -forward.x, 0);
		if (frameSpec) { // camera directions, in the moving frame
			const inv = frameObj.quaternion.clone().invert();
			forward.applyQuaternion(inv);
			right.applyQuaternion(inv);
		}
		let f = (has("arrowup", "w") ? 1 : 0) - (has("arrowdown", "s") ? 1 : 0);
		let r = (has("arrowright", "d") ? 1 : 0) - (has("arrowleft", "a") ? 1 : 0);
		let u = (has("r", "pageup") ? 1 : 0) - (has("f", "pagedown") ? 1 : 0);
		let turn = (has("q") ? 1 : 0) - (has("e") ? 1 : 0);
		const changes = {};
		if (sm) {
			// (a little faster than the keys at full deflection: it's proportional, so fine moves are easy)
			const k = spec.spaceMouseSpeed ?? 1.6;
			r += k * sm.move[0];
			f += k * sm.move[1];
			u += k * sm.move[2];
			if (rotKeys.length === 3 && (sm.turn[0] || sm.turn[1])) {
				// Tilting: a turn about the camera's right and forward axes (in the target's frame), added to the
				// target's rotation; twisting: its yaw (below), as with Q / E.
				const rate = (spec.spaceMouseTilt ?? 45) * DEG * dt;
				const w = new THREE.Vector3()
					.addScaledVector(right, sm.turn[0])
					.addScaledVector(forward, sm.turn[1]);
				const angle = w.length() * rate;
				const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(values[rotKeys[0]] * DEG, values[rotKeys[1]] * DEG, values[rotKeys[2]] * DEG, "ZYX"));
				q.premultiply(new THREE.Quaternion().setFromAxisAngle(w.normalize(), angle));
				const e = new THREE.Euler().setFromQuaternion(q, "ZYX");
				changes[rotKeys[0]] = e.x / DEG;
				changes[rotKeys[1]] = e.y / DEG;
				changes[rotKeys[2]] = e.z / DEG;
			}
			turn += (spec.spaceMouseTurn ?? 1.5) * sm.turn[2];
		}
		if (f || r) {
			changes[posKeys[0]] = values[posKeys[0]] + (forward.x * f + right.x * r) * speed * dt;
			changes[posKeys[1]] = values[posKeys[1]] + (forward.y * f + right.y * r) * speed * dt;
		}
		if (u) changes[posKeys[2]] = values[posKeys[2]] + u * speed * dt;
		if (turn && rotKeys.length === 3) {
			let yaw = (changes[rotKeys[2]] ?? values[rotKeys[2]]) + turn * (spec.jogTurn ?? 60) * dt;
			if (yaw > 180) yaw -= 360;
			if (yaw < -180) yaw += 360;
			changes[rotKeys[2]] = yaw;
		}
		setValues(changes);
	}

	// Driving: the joystick or the arrow keys give the forward speed and the turn rate, sent when they change and
	// again every 0.4 s while not zero (the server stops the vehicle if they aren't).
	let driveSent = { f: 0, s: 0, t: 0, at: 0 };
	function drive(now) {
		if (!driveSpec) return;
		const fc = byKey.get(driveSpec.forward), tc = byKey.get(driveSpec.turn), sc = sideways && byKey.get(sideways);
		let f = 0, sv = 0, t = 0;
		const key = (k) => (held.has(k) ? 1 : 0);
		if (usable) {
			const sm = smDrive && pageFocused() ? space?.state() : null;
			if (sm) {
				f = Math.max(-1, Math.min(1, sm.move[1]));
				if (sideways) sv = Math.max(-1, Math.min(1, -sm.move[0]));
				t = Math.max(-1, Math.min(1, sm.turn[2] + (sideways ? 0 : -sm.move[0])));
			} else if (padOffset) {
				f = -padOffset[1];
				if (sideways) sv = -padOffset[0];
				else t = -padOffset[0];
			} else {
				f = key("arrowup") - key("arrowdown");
				if (sideways) sv = key("arrowleft") - key("arrowright");
				else t = key("arrowleft") - key("arrowright");
			}
			if (sideways && !(smDrive && space?.state())) t = turnHeld || key(",") - key(".");
		}
		// A little dead zone, so a thumb on the joystick doesn't creep.
		const dz = (v) => (Math.abs(v) < 0.08 ? 0 : v);
		const fv = Math.round(dz(f) * Number(fc.max) * 1000) / 1000;
		const svv = sc ? Math.round(dz(sv) * Number(sc.max) * 1000) / 1000 : 0;
		const tv = Math.round(dz(t) * Number(tc.max) * 10) / 10;
		const changed = fv !== driveSent.f || svv !== driveSent.s || tv !== driveSent.t;
		if (!changed && ((fv === 0 && svv === 0 && tv === 0) || now - driveSent.at < 400)) return;
		if (changed && now - driveSent.at < 60) return; // at most ~16 a second
		driveSent = { f: fv, s: svv, t: tv, at: now };
		const out = { [driveSpec.forward]: fv, [driveSpec.turn]: tv };
		if (sideways) out[sideways] = svv;
		ctx.post(out);
		for (const [k, v] of Object.entries(out)) ctx.show(k, v);
	}

	// -- state from the server ----------------------------------------------------
	function update(status) {
		usable = !ctx.isViewer && status.status === "running" && !status.recording?.cached;
		const now = performance.now();
		if (status.controls && !gizmo.dragging && !drag) {
			for (const key of Object.keys(values)) {
				if (!(key in status.controls)) continue;
				if (now - (sentAt.get(key) ?? -1e9) < STATUS_HOLD_MS || (inFlight && pending && key in pending)) continue;
				values[key] = Number(status.controls[key]);
			}
			placeProxy();
		}
		showGizmo();
		for (const el of [bar, hint, height]) el.classList.toggle("disabled", !usable);
		bar.classList.toggle("hidden", ctx.isViewer);
		height.classList.toggle("hidden", ctx.isViewer || !zControl);
		if (pad) {
			pad.classList.toggle("hidden", ctx.isViewer);
			pad.classList.toggle("disabled", !usable);
		}
		if (!usable) host.classList.remove("manip-grab");
		updateBar();
	}

	function frame() {
		gizmo.camera = ctx.camera();
		if (gapKey && grip.gapNow && performance.now() - (sentAt.get(gapKey) ?? -1e9) > STATUS_HOLD_MS) {
			const v = Number((ctx.scalars() || {})[grip.gapNow]);
			if (Number.isFinite(v) && Math.abs(v - values[gapKey]) > 0.5) {
				values[gapKey] = v;
				updateBar();
			}
		}
		placeFrame();
		updateGated();
		if (spec.reach) {
			const out = outOfReach();
			marker.material.color.setHex(out ? 0xe02424 : 0xff8a1f);
			reachNote.classList.toggle("hidden", !out);
			if (out) {
				const self = Number((ctx.scalars() || {})[spec.reach]) < -0.5;
				reachNote.textContent = self ? "Would hit itself" : "Out of reach";
				reachNote.title = self
					? "The arm would hit itself or its cart on the way to the target: the gripper waits where it got to (the red dot is the target). Drag the gripper to go on from where it is, or press Home."
					: "The arm can't reach the target: the gripper waits where it got to (the red dot is the target). Drag the gripper to go on from where it is, or press Home.";
			}
		}
		tick();
	}

	placeProxy();
	updateBar();
	if (!ctx.isViewer) {
		try {
			if (!localStorage.getItem("sofaweb:manipHintSeen")) {
				hint.classList.remove("hidden");
				localStorage.setItem("sofaweb:manipHintSeen", "1");
			}
		} catch {}
	}
	return { update, frame };
}
