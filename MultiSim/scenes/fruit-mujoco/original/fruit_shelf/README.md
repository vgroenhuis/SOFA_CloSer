# Fruit shelf model

A supermarket fruit display (Jumbo), modelled from 19 photos (not included; on the server in ~/fruit/photos, 1.jpg ...
19.jpg, 2000 x 1126): black folding crates leaning 12° towards the aisle in three rising rows (grape punnets; green
and gold kiwis; cantaloupe and galia melons, mangos, coconuts, mini watermelons; nets of mandarins, juice oranges and
hand oranges), a top shelf of shallow crates above the back (pomegranates, passion fruit, Zespri kiwi boxes,
pineapples, limes, lemons, lemon and lime nets, grapefruit, oranges), price tags on the crates (sold-out products'
crates empty, as on the photos). About 6 m long, 1.2 m deep.

## Files
- `catalog.py`: the products (name, price, shape, size, mass, the photo crop of their skin or top) and the layout
  (sections of crates, rows, what each crate holds and how many).
- `geometry.py`: the crates' poses, the frame's boxes, each product's body (collision geoms, mass, meshes); shared by
  `settle.py` and the scene.
- `textures.py`: cuts `tex/` from the photos (fruit skins, punnet tops), draws the price tags, the crates' sides and
  floor, the plinth's wood. The images are stored sRGB-encoded once more (the viewer draws them without colour
  management).
- `settle.py`: drops the fruit into the crates (MuJoCo, all free, 6 s) and writes `placements.json` (where each unit
  came to rest). Fruit that rolls into another crate stays there; fruit that falls out is left out.

## Rebuild (after a change to catalog.py)
    FONTS=<folder with DejaVuSans*.ttf> uv run --no-project --with pillow --with numpy python textures.py
    <python with mujoco and numpy> settle.py 6

## Accuracy
Sizes, masses and counts are estimates from the photos, not measured; prices as on the tags where legible (the
pineapple's is a guess). Round fruit is a sphere or an ellipsoid, a net a rigid cluster of spheres, a punnet a box.
