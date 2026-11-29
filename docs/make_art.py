"""Draw the Genuinote icon (512/64 px) and the 1280x640 social card with Pillow."""
from PIL import Image, ImageDraw, ImageFont

INK, PAPER, HUMAN, AI, MUTED = (22, 20, 15), (247, 245, 240), (69, 160, 116), (214, 76, 58), (150, 144, 132)
BARS = [0.30, 0.55, 0.85, 0.62, 0.95, 0.70, 0.42, 0.78, 0.50, 0.34]


def icon(size):
    s = 4  # supersample
    W = size * s
    im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, W - 1, W - 1], radius=int(W * 0.22), fill=INK)
    n, pad = 7, W * 0.2
    bw = (W - 2 * pad) / (n * 1.6)
    for i, h in enumerate(BARS[:n]):
        x0 = pad + i * bw * 1.6 + bw * 0.3
        hh = (W - 2 * pad) * h
        y0 = W / 2 - hh / 2
        col = AI if i == 4 else PAPER
        d.rounded_rectangle([x0, y0, x0 + bw, y0 + hh], radius=bw / 2, fill=col)
    return im.resize((size, size), Image.LANCZOS)


def card():
    W, H = 1280, 640
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    big = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 92)
    mid = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 38)
    small = ImageFont.truetype("C:/Windows/Fonts/segoeuisl.ttf", 30)
    im.paste(icon(150), (90, 90), icon(150))
    d.text((90, 280), "Genuinote", font=big, fill=INK)
    d.text((92, 400), "Find AI-generated songs in your", font=mid, fill=INK)
    d.text((92, 448), "own music library. Locally.", font=mid, fill=INK)
    d.text((92, 540), "pip install genuinote", font=small, fill=MUTED)
    # right side: a "library" with scores
    rows = [("Midnight Drive", 8, HUMAN), ("Neon Heart (Official)", 94, AI), ("Old Porch Song", 12, HUMAN),
            ("Summer Camp", 88, AI), ("Field Recording 3", 3, HUMAN), ("Lost In You", 61, (196, 140, 20))]
    x0, y0 = 760, 120
    f = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 28)
    fb = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 28)
    d.rounded_rectangle([x0 - 30, y0 - 30, W - 70, y0 + 6 * 64 + 10], radius=24, fill=(255, 255, 255),
                        outline=(227, 223, 213), width=2)
    for i, (name, sc, col) in enumerate(rows):
        y = y0 + i * 64
        d.text((x0, y), name, font=f, fill=INK)
        tw = d.textlength(str(sc), font=fb)
        d.text((W - 110 - tw, y), str(sc), font=fb, fill=col)
        if i < len(rows) - 1:
            d.line([x0, y + 50, W - 100, y + 50], fill=(235, 232, 225), width=2)
    return im


if __name__ == "__main__":
    icon(512).save("icon-512.png")
    icon(64).save("icon-64.png")
    card().save("social.png")
    print("ok")
