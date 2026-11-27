// A 3Dconnexion SpaceMouse (USB, its wireless receiver or Bluetooth) read
// directly with WebHID (Chrome and Edge; not Firefox or Safari). The page
// asks for it once (a click: the browser shows its device chooser); after
// that it reconnects by itself whenever the page loads and the device is on.
//
// The raw HID axes (each about -350..350): translation x right, y towards
// you, z down; rotation about those same axes (right-handed). Older devices
// send translation (report 1, 6 bytes) and rotation (report 2) apart, newer
// ones both in report 1 (12 bytes); report 3 holds the buttons (a bitmask).
//
// `onButton(index, down, all)`: a button pressed (down) or let go; `all`: the bitmask of those held now.
//
// `state()` gives the axes in the viewer's terms, scaled to -1..1 with a dead
// zone and a gentle curve (fine moves near the middle):
//   move: [right, forward, up], turn: [about right, about forward, about up]
// both right-handed, so the gripper tilts and turns as the cap does.

const FULL = 350; // a full deflection, raw
const DEAD = 0.08; // the dead zone (a resting hand doesn't creep)
const STALE_MS = 600; // no report for this long: treated as at rest (a lost "released" report over Bluetooth must not leave it moving)

export function spaceMouseSupported() {
	return typeof navigator !== "undefined" && "hid" in navigator && window.isSecureContext !== false;
}

export function createSpaceMouse({ onButton, onChange } = {}) {
	let device = null;
	const raw = [0, 0, 0, 0, 0, 0];
	let lastReport = 0;
	let buttons = 0;

	const shape = (v) => {
		const n = Math.max(-1, Math.min(1, v / FULL));
		const a = Math.abs(n);
		return a < DEAD ? 0 : Math.sign(n) * Math.pow((a - DEAD) / (1 - DEAD), 1.6);
	};

	function onReport(event) {
		const { reportId, data } = event;
		const int16 = (i) => data.getInt16(i, true);
		if (reportId === 1 && data.byteLength >= 12) {
			for (let i = 0; i < 6; i++) raw[i] = int16(2 * i);
			lastReport = performance.now();
		} else if (reportId === 1 && data.byteLength >= 6) {
			for (let i = 0; i < 3; i++) raw[i] = int16(2 * i);
			lastReport = performance.now();
		} else if (reportId === 2 && data.byteLength >= 6) {
			for (let i = 0; i < 3; i++) raw[3 + i] = int16(2 * i);
			lastReport = performance.now();
		} else if (reportId === 3 && data.byteLength >= 1) {
			const now = data.byteLength >= 2 ? data.getUint16(0, true) : data.getUint8(0);
			const changed = now ^ buttons;
			buttons = now;
			for (let b = 0; b < 16; b++) if (changed & (1 << b)) onButton?.(b, !!(now & (1 << b)), now);
		}
	}

	async function open(d) {
		if (!d) return false;
		try {
			if (!d.opened) await d.open();
		} catch (err) {
			console.warn("SpaceMouse: can't open it", err);
			return false;
		}
		if (device && device !== d) device.removeEventListener("inputreport", onReport);
		device = d;
		device.addEventListener("inputreport", onReport);
		raw.fill(0);
		onChange?.();
		return true;
	}

	// (3Dconnexion's vendor ids: 0x256f, and Logitech's 0x046d for the older ones; any multi-axis controller)
	const FILTERS = [{ vendorId: 0x256f }, { vendorId: 0x046d, usagePage: 0x01, usage: 0x08 }, { usagePage: 0x01, usage: 0x08 }];
	const isSpaceMouse = (d) => d.vendorId === 0x256f ||
		d.collections?.some((c) => c.usagePage === 0x01 && c.usage === 0x08);

	async function connect() {
		if (!spaceMouseSupported()) return false;
		const picked = await navigator.hid.requestDevice({ filters: FILTERS });
		// (a device can show up as several HID interfaces: the multi-axis one is the one we want)
		const d = picked.find((x) => x.collections?.some((c) => c.usagePage === 0x01 && c.usage === 0x08)) || picked[0];
		return open(d);
	}

	async function reconnect() {
		if (!spaceMouseSupported()) return false;
		const known = (await navigator.hid.getDevices()).filter(isSpaceMouse);
		const d = known.find((x) => x.collections?.some((c) => c.usagePage === 0x01 && c.usage === 0x08)) || known[0];
		return d ? open(d) : false;
	}

	if (spaceMouseSupported()) {
		navigator.hid.addEventListener("connect", (event) => {
			if (!device && isSpaceMouse(event.device)) open(event.device);
		});
		navigator.hid.addEventListener("disconnect", (event) => {
			if (event.device === device) {
				device.removeEventListener("inputreport", onReport);
				device = null;
				raw.fill(0);
				buttons = 0;
				onChange?.();
			}
		});
	}

	function state() {
		if (!device || performance.now() - lastReport > STALE_MS) return null;
		const [x, y, z, rx, ry, rz] = raw.map(shape);
		// (raw: x right, y towards you, z down; turned half a turn about x: right, forward, up)
		const move = [x, -y, -z];
		const turn = [rx, -ry, -rz];
		if (![...move, ...turn].some((v) => v !== 0)) return null;
		return { move, turn };
	}

	return {
		connect,
		reconnect,
		state,
		get connected() { return !!device; },
		get buttons() { return device ? buttons : 0; },
		get name() { return device?.productName || "SpaceMouse"; },
	};
}
