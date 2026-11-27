"""Makes tex/ from the photos (FRUIT_PHOTOS, default ~/fruit/photos): each product's crop (catalog.py), the price
tags (drawn: name and price, as the store's electronic tags), the crates' slatted sides and the plinth's wood.

    uv run --no-project --with pillow --with numpy python textures.py   (FONTS=<folder with DejaVuSans*.ttf>)"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from catalog import PRODUCTS, SOLD_OUT, SALE  # noqa: E402

PHOTOS = os.environ.get('FRUIT_PHOTOS', os.path.expanduser('~/fruit/photos'))
FONTS = os.environ.get('FONTS', '/usr/share/fonts/truetype/dejavu')
OUT = os.path.join(HERE, 'tex')


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONTS, 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)


def crop(photo, box, size):
    im = Image.open(os.path.join(PHOTOS, f'{photo}.jpg')).convert('RGB').crop(box)
    w, h = im.size
    s = size / max(w, h)
    return im.resize((max(8, round(w * s)), max(8, round(h * s))), Image.LANCZOS)


def for_viewer(im):
    """The image as the viewer needs it to show the photo's colours: it decodes the image's sRGB to linear and draws
    that without encoding it again (colour management off), which darkens and saturates a photo (a brown kiwi turns
    orange). So the image is stored sRGB-encoded once more: decoded, it's the photo again."""
    a = np.asarray(im.convert('RGB'), float) / 255
    enc = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return Image.fromarray((enc * 255).round().clip(0, 255).astype(np.uint8))


def tag(name, price, sale=False):
    """An electronic price tag (300 x 200 px): white (red for an offer), the name top left, the price big."""
    W, H = 300, 200
    bg, fg = ((205, 30, 40), (255, 255, 255)) if sale else ((246, 246, 244), (20, 20, 20))
    im = Image.new('RGB', (W, H), (25, 25, 25))
    d = ImageDraw.Draw(im)
    d.rectangle([8, 8, W - 9, H - 9], fill=bg)
    f = font(17, True)
    words, lines = ('Jumbo ' + name).split(), ['']
    for w in words:
        if d.textlength((lines[-1] + ' ' + w).strip(), font=f) > W - 40 and lines[-1]:
            lines.append(w)
        else:
            lines[-1] = (lines[-1] + ' ' + w).strip()
    for i, line in enumerate(lines[:3]):
        d.text((20, 18 + 21 * i), line, font=f, fill=fg)
    euro, cents = price.split('.')
    fb = font(78, True)
    fc = font(36, True)
    wb = d.textlength(euro, font=fb)
    x = W - 30 - wb - d.textlength(cents, font=fc)
    d.text((x, 92), euro, font=fb, fill=fg)
    d.text((x + wb + 2, 98), cents, font=fc, fill=fg)
    if sale:
        d.text((20, 100), '1 voor', font=font(20), fill=fg)
    else:  # (the small print: origin, class)
        for i in range(3):
            d.line([20, 110 + 16 * i, 110, 110 + 16 * i], fill=(150, 150, 150), width=5)
    return im


def crate_side():
    """A folding crate's side: black plastic with a row of slots and a rim (512 x 128)."""
    W, H = 512, 128
    im = Image.new('RGB', (W, H), (34, 35, 37))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 14], fill=(44, 45, 48))
    for x in range(14, W - 30, 34):
        d.rounded_rectangle([x, 40, x + 22, 92], 5, fill=(12, 12, 13))
    d.rectangle([0, H - 12, W, H], fill=(44, 45, 48))
    rng = np.random.default_rng(1)
    a = np.asarray(im, float) + rng.normal(0, 3, (H, W, 1))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def crate_floor():
    """A crate's floor: black, a little dusty (256 x 256)."""
    rng = np.random.default_rng(2)
    a = np.full((256, 256, 3), 30.0) + rng.normal(0, 4, (256, 256, 1))
    for _ in range(400):  # (dust)
        x, y = rng.integers(0, 256, 2)
        a[y, x:x + rng.integers(1, 5)] += rng.uniform(20, 60)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def wood():
    """The plinth's wood (512 x 128): from photo 4's plinth (oak-look laminate)."""
    return crop(4, (0, 925, 800, 1100), 512).resize((512, 128))


def main():
    os.makedirs(OUT, exist_ok=True)
    for key, p in PRODUCTS.items():
        ph, *box = p['crop']
        if p['shape'] != 'box':  # (a fruit: 8% in from its box, so the photo's background doesn't show at its edge)
            dx, dy = 0.08 * (box[2] - box[0]), 0.08 * (box[3] - box[1])
            box = [round(box[0] + dx), round(box[1] + dy), round(box[2] - dx), round(box[3] - dy)]
        for_viewer(crop(ph, box, 256)).save(os.path.join(OUT, f'{key}.jpg'), quality=88)
        for_viewer(tag(p['name'], p['price'], key in SALE)).save(os.path.join(OUT, f'tag_{key}.jpg'), quality=90)
    for key, (name, price) in SOLD_OUT.items():
        for_viewer(tag(name, price, key in SALE)).save(os.path.join(OUT, f'tag_{key}.jpg'), quality=90)
    for_viewer(crate_side()).save(os.path.join(OUT, 'crate_side.jpg'), quality=90)
    for_viewer(crate_floor()).save(os.path.join(OUT, 'crate_floor.jpg'), quality=90)
    for_viewer(wood()).save(os.path.join(OUT, 'wood.jpg'), quality=88)


if __name__ == '__main__':
    main()
