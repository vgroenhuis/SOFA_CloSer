"""The fruit shelf's products and layout, read off the user's 19 photos of a Jumbo fruit display (not included;
FRUIT_PHOTOS: their folder, 1.jpg ... 19.jpg, 2000 x 1126). Sizes are estimates (cm), prices as on the tags where
they're legible.

A product's `shape`:
  'sphere' (d), 'ellipsoid' (x, y, z: its long axis x), 'box' (x, y, z), 'net' (`fruit`: the fruit it holds, `n`: how
  many, `grid`: their arrangement nx x ny x nz)
and its `crop`: the photo and the box (x0, y0, x1, y1) in it its texture is cut from (a fruit seen from the side,
its long axis horizontal; a punnet or box from above)."""

# name, price, shape, size [cm], mass [kg] (each), texture crop (photo, box)
PRODUCTS = {
    # ---- the top shelf
    'pomegranate': dict(name='Granaatappel', price='1.79', shape='sphere', size=(9.5,), mass=0.35,
                        crop=(7, 617, 224, 697, 304)),
    'passion': dict(name='Passievrucht 6 stuks', price='3.99', shape='box', size=(18, 13, 6), mass=0.33,
                    crop=(7, 736, 200, 836, 300)),
    'kiwi_bio_box': dict(name='Zespri Bio Kiwi', price='4.39', shape='box', size=(17, 12, 7), mass=0.45,
                         crop=(7, 1271, 200, 1386, 279)),
    'pineapple': dict(name='Ananas', price='2.49', shape='ellipsoid', size=(24, 12, 12), mass=1.4,
                      crop=(5, 465, 25, 595, 160), crown=True),
    'lime': dict(name='Limoenen', price='0.99', shape='sphere', size=(5.5,), mass=0.07,
                 crop=(5, 1175, 106, 1225, 156)),
    'lemon': dict(name='Citroenen', price='1.65', shape='ellipsoid', size=(8.5, 6.2, 6.2), mass=0.13,
                  crop=(5, 1412, 108, 1496, 176)),
    'lemon_net': dict(name='Citroenen 500 g', price='2.50', shape='net', fruit='lemon', grid=(2, 2, 1), mass=0.5,
                      net='yellow', crop=(5, 1425, 113, 1485, 173)),
    'lime_net_bio': dict(name='Bio limoenen', price='1.99', shape='net', fruit='lime', grid=(3, 2, 1), mass=0.42,
                         net='green', crop=(5, 1175, 106, 1225, 156)),
    'grapefruit': dict(name='Grapefruit rood', price='2.39', shape='sphere', size=(10.5,), mass=0.4,
                       crop=(1, 1117, 148, 1193, 224)),
    'orange': dict(name='Handsinaasappels los', price='2.79', shape='sphere', size=(8.5,), mass=0.25,
                   crop=(1, 1438, 205, 1532, 299)),
    'orange_net_bio': dict(name='Bio handsinaasappels', price='3.29', shape='net', fruit='orange', grid=(3, 2, 1),
                           mass=1.5, net='red', crop=(1, 1438, 205, 1532, 299)),
    # ---- the lower tiers
    'grapes_red': dict(name='Druiven rood pitloos', price='2.79', shape='box', size=(18, 12, 8), mass=0.52,
                       crop=(7, 689, 750, 864, 843)),
    'grapes_crisp': dict(name='Autumn Crisp druif', price='3.29', shape='box', size=(18, 12, 8), mass=0.52,
                         crop=(7, 897, 743, 1057, 821)),
    'kiwi_green': dict(name='Zespri Kiwi Green', price='3.19', shape='ellipsoid', size=(7, 5.5, 5.5), mass=0.1,
                       crop=(7, 1408, 902, 1478, 952)),
    'kiwi_gold': dict(name='Zespri Kiwi SunGold', price='3.85', shape='ellipsoid', size=(7, 5.5, 5.5), mass=0.1,
                      crop=(5, 459, 620, 521, 662)),
    'kiwi_gold_pack': dict(name='Zespri Kiwi SunGold verpakt', price='6.99', shape='box', size=(20, 13, 7), mass=0.78,
                           crop=(7, 1564, 471, 1736, 564)),
    'cantaloupe': dict(name='Meloen cantaloupe', price='2.99', shape='sphere', size=(14,), mass=1.2,
                       crop=(5, 793, 642, 929, 778)),
    'mango': dict(name='Mango', price='1.99', shape='ellipsoid', size=(13, 9, 8), mass=0.45,
                  crop=(5, 679, 523, 775, 581)),
    'galia': dict(name='Meloen galia', price='2.99', shape='ellipsoid', size=(16, 14.5, 14.5), mass=1.3,
                  crop=(5, 1270, 775, 1445, 940)),
    'coconut': dict(name='Bio kokosnoot', price='1.49', shape='ellipsoid', size=(12, 11, 11), mass=0.6,
                    crop=(5, 1290, 575, 1400, 685)),
    'watermelon': dict(name='Mini watermeloen', price='2.49', shape='ellipsoid', size=(22, 18, 18), mass=3.2,
                       crop=(5, 1236, 365, 1364, 493)),
    'mandarin_net': dict(name='Mandarijnen 1 kg', price='1.99', shape='net', fruit='mandarin', grid=(3, 2, 2),
                         mass=1.0, net='red', crop=(4, 289, 624, 355, 690), sale='2.19'),
    'pers_net': dict(name='Perssinaasappelen 2 kg', price='2.29', shape='net', fruit='pers', grid=(3, 2, 2),
                     mass=2.0, net='green', crop=(1, 1311, 473, 1383, 545)),
    'hand_net': dict(name='Handsinaasappelen', price='2.95', shape='net', fruit='hand', grid=(3, 2, 1), mass=1.5,
                     net='red', crop=(1, 1504, 613, 1584, 693)),
}
# the fruit inside the nets (diameter [cm])
NET_FRUIT = {'lemon': (8.5, 6.2, 6.2), 'lime': (5.5, 5.5, 5.5), 'orange': (8.0, 8.0, 8.0), 'mandarin': (6.2, 6.2, 5.6),
             'pers': (7.2, 7.2, 7.0), 'hand': (8.0, 8.0, 7.6)}

# The display (left to right, seen from the aisle). The lower part: three sections of tilted crates in rows going
# back and up (row 0 at the front); the top shelf: one row of shallow crates above the back. A crate: (product or
# None (empty), how many, the price tag's product (or None)). Counts: as on the photos (a second layer on top where
# the photos show heaps).
SECTIONS = [  # (crate width, depth [cm], columns: [row 0, row 1, ...])
    (40, 60, [[(None, 0, 'grapes_white'), (None, 0, None)],
              [('grapes_red', 14, 'grapes_red'), ('grapes_red', 12, None)],
              [('grapes_crisp', 12, 'grapes_crisp'), (None, 0, 'kaki')]]),
    (40, 40, [[('kiwi_green', 15, 'kiwi_green'), ('kiwi_green', 12, None), (None, 0, 'kiwi_green_pack')],
              [(None, 0, 'kiwi_gold'), ('kiwi_gold', 10, None), ('kiwi_gold_pack', 3, 'kiwi_gold_pack')],
              [('cantaloupe', 4, 'cantaloupe'), ('mango', 9, 'mango'), (None, 0, 'mango3')],
              [('galia', 2, 'galia'), ('coconut', 5, 'coconut'), ('watermelon', 5, 'watermelon')]]),
    (64, 40, [[('mandarin_net', 10, 'mandarin_net'), ('mandarin_net', 10, None), ('mandarin_net', 9, None)],
              [('mandarin_net', 10, None), ('mandarin_net', 10, None), ('mandarin_net', 9, None)],
              [('pers_net', 8, 'pers_net'), ('pers_net', 8, None), ('pers_net', 7, None)],
              [('pers_net', 8, None), ('pers_net', 8, None), ('pers_net', 7, None)],
              [('hand_net', 8, 'hand_net'), ('hand_net', 7, None), ('hand_net', 7, None)]]),
]
TOP = (40, 30, [('pomegranate', 7, 'pomegranate'), ('pomegranate', 7, None), ('passion', 4, 'passion'),
                (None, 0, None), ('kiwi_bio_box', 6, 'kiwi_bio_box'), (None, 0, None), ('pineapple', 3, 'pineapple'),
                ('lime', 40, 'lime'), ('lemon', 28, 'lemon'), ('lemon_net', 7, 'lemon_net'),
                ('lemon_net', 7, None), ('lime_net_bio', 7, 'lime_net_bio'), ('grapefruit', 6, 'grapefruit'),
                ('orange', 10, 'orange'), ('orange_net_bio', 4, 'orange_net_bio')])
# price tags of products that are sold out (an empty crate): name, price
SOLD_OUT = {'grapes_white': ('Druiven wit pitloos', '2.19'), 'kaki': ('Kakifruit', '3.55'),
            'kiwi_green_pack': ('Kiwi groen verpakt', '6.49'), 'mango3': ('Mango 3 stuks', '3.49')}
SALE = {'grapes_white', 'mandarin_net'}  # red tags ("1 voor")

# the display's build [cm]
TILT_DEG = 12.0          # the lower crates lean towards the aisle by this much
TOP_TILT_DEG = 6.0
ROW0_Z = 52.0            # the front row's crates' front bottom edge
CRATE_H = 12.0           # the lower crates' height (inside depth ~ 11)
TOP_CRATE_H = 10.0
ROW_RISE = 10.0          # each row's front edge this much above the row before's back bottom
TOP_Z = 128.0            # the top shelf's plate (its top)
TOP_Y = 72.0             # its front edge, from the display's front
TOP_DEPTH = 40.0
WALL = 1.0               # a crate's wall
