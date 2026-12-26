"""Run with a photo path, or use eyes.png. Space pauses, R restarts, Esc exits."""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

EYES = Path(__file__).with_name("eyes.png")
WORDS = """English|I love you
French|Je t’aime
Spanish|Te amo
Italian|Ti amo
Portuguese|Eu te amo
German|Ich liebe dich
Dutch|Ik hou van jou
Afrikaans|Ek is lief vir jou
Swedish|Jag älskar dig
Danish|Jeg elsker dig
Norwegian|Jeg elsker deg
Icelandic|Ég elska þig
Finnish|Rakastan sinua
Estonian|Ma armastan sind
Latvian|Es tevi mīlu
Lithuanian|Aš tave myliu
Polish|Kocham cię
Czech|Miluji tě
Slovak|Ľúbim ťa
Slovenian|Ljubim te
Croatian|Volim te
Serbian|Волим те
Bulgarian|Обичам те
Ukrainian|Я тебе кохаю
Russian|Я тебя люблю
Greek|Σ’ αγαπώ
Turkish|Seni seviyorum
Romanian|Te iubesc
Hungarian|Szeretlek
Albanian|Të dua
Welsh|Dw i’n dy garu di
Irish|Tá grá agam duit
Basque|Maite zaitut
Catalan|T’estimo
Galician|Quérote
Esperanto|Mi amas vin
Swahili|Nakupenda
Zulu|Ngiyakuthanda
Xhosa|Ndiyakuthanda
Somali|Waan ku jeclahay
Indonesian|Aku cinta kamu
Malay|Saya cinta padamu
Filipino|Mahal kita
Vietnamese|Anh yêu em
Hawaiian|Aloha au iā ʻoe
Māori|Kei te aroha au ki a koe
Japanese|愛してる
Korean|사랑해
Mandarin|我爱你
Hindi|Main tumse pyaar karta hoon
Marathi|Mi tujhyavar prem karto
Bengali|Ami tomake bhalobashi
Tamil|Naan unnai kadhalikkiren
Telugu|Nenu ninnu premistunnanu
Kannada|Naanu ninnannu preetisuttene
Malayalam|Njan ninne snehikkunnu
Punjabi|Main tenu pyaar karda haan
Persian|Dooset daram
Arabic|Ana uhibbuk
Nepali|Ma timilai maya garchhu"""
PHRASES = dict(line.split('|') for line in WORDS.splitlines())
SIZE, SIDE, FPS = 3600, 720, 30


def portrait(path):
    if path:
        with Image.open(path) as source:
            photo = ImageOps.fit(ImageOps.exif_transpose(source).convert('L'), (SIDE, SIDE))
            gray = np.asarray(photo)
    else:
        with Image.open(EYES) as source:
            strip = np.asarray(ImageOps.contain(source.convert('L'), (SIDE, SIDE)))
        gray = np.zeros((SIDE, SIDE), np.float32)
        h, w = strip.shape
        y, x = (SIDE-h)//2, (SIDE-w)//2
        fade = np.sin(np.linspace(0, np.pi, h))[:, None] ** 2
        gray[y:y+h, x:x+w] = strip * fade
    low, high = np.percentile(gray, [2, 98])
    return np.clip((gray-low)/max(high-low, 1), 0, 1).astype('float32')


def lettering(gray):
    rng = random.Random(23)
    sheet = Image.new('L', (SIZE, SIZE))
    pen = ImageDraw.Draw(sheet)
    names = list(PHRASES)
    fonts = {key: ImageFont.truetype(file, 21) for key, file in
             [('default','georgiab.ttf'), ('Japanese','YuGothB.ttc'),
              ('Korean','malgunbd.ttf'), ('Mandarin','msyhbd.ttc')]}
    positions = []
    bag = []
    for y in range(0, SIZE, 24):
        x = rng.randrange(-140, 0)
        while x < SIZE:
            if not bag:
                bag = names.copy()
                rng.shuffle(bag)
            name = bag.pop()
            word = PHRASES[name]
            font = fonts.get(name, fonts['default'])
            width = round(font.getlength(word))
            pen.text((x, y+19), word, 255, font=font, anchor='ls')
            if x >= 0 and x+width <= SIZE:
                positions.append((name, x+width/2, y+12, width))
            x += width+11
    # Modulate only the ink. A small halo keeps fine strokes visible at a distance.
    ink = np.asarray(sheet).astype('float32')/255
    tone = cv2.resize(gray, (SIZE, SIZE))
    light = (0.065 + 0.935*tone**0.85)
    mask = ink*light
    halo = cv2.GaussianBlur(mask, (0, 0), 2.2)
    texture = np.clip(220*mask + 175*halo, 0, 255).astype('uint8')
    return [cv2.resize(texture, (n,n), interpolation=cv2.INTER_AREA)
            for n in (720, 1440, 3600)], positions


def smooth(x):
    x = min(1, max(0, x))
    return x*x*(3-2*x)


def caption(frame, text, y, size, italic=False):
    canvas = Image.fromarray(frame)
    font = ImageFont.truetype('georgiai.ttf' if italic else 'georgiab.ttf', size)
    ImageDraw.Draw(canvas).text((360,y), text, (224,244,255), font, anchor='mm',
                                stroke_width=2, stroke_fill=(8,14,27))
    return np.array(canvas)


def animation(gray):
    levels, positions = lettering(gray)
    stops = []
    for name, u, v in [('Icelandic', .18,.49), ('Filipino', .32,.52),
                       ('Persian', .75,.51), ('Marathi', .88,.49)]:
        stops.append(min((p for p in positions if p[0]==name),
                         key=lambda p: (p[1]/SIZE-u)**2+(p[2]/SIZE-v)**2
                         - .035*gray[int(p[2]/5),int(p[1]/5)]))
    intro = caption(np.zeros((720,720,3),np.uint8), 'I love you', 360, 93)
    intro = cv2.addWeighted(intro,1,cv2.GaussianBlur(intro,(0,0),13),1.6,0)
    palette = np.array([[6,9,16],[19,39,72],[67,129,190],[164,210,251],[234,248,255]])
    lut = np.stack([np.interp(np.arange(256), [0,36,105,190,255], c)
                    for c in palette.T], axis=1).astype('uint8')

    def render(t):
        if t < .85:
            return intro
        x = y = SIZE/2
        zoom = 14**(1-smooth((t-1.25)/4))
        label = None
        if t >= 6.5:
            k = min(3, int((t-6.5)/2))
            phase = t-6.5-2*k
            name, tx, ty, width = stops[k]
            blend = smooth(phase/.85)
            if k:
                _, x, y, previous = stops[k-1]
                zoom = min(16, SIZE*.72/previous)
            x += (tx-x)*blend
            y += (ty-y)*blend
            zoom = zoom**(1-blend)*min(16,SIZE*.72/width)**blend
            if phase > .75 and t < 14.5:
                label = name
            back = smooth((t-14.5)/1.5)
            x += (SIZE/2-x)*back
            y += (SIZE/2-y)*back
            zoom **= 1-back
        level = levels[0 if zoom < 1.4 else 1 if zoom < 3 else 2]
        scale = SIDE*zoom/len(level)
        matrix = np.float32([[scale,0,360-x*zoom/5],[0,scale,360-y*zoom/5]])
        view = cv2.warpAffine(level, matrix, (SIDE,SIDE))
        frame = lut[view]
        if label:
            frame = caption(frame, label, 294, 27, True)
        if t < 1.55:
            a = smooth((t-.85)/.7)
            frame = cv2.addWeighted(frame,a,intro,1-a,0)
        if 1.55 <= t < 4.4:
            frame = caption(frame, 'one love, every language', 48, 32, True)
        elif 5.35 <= t < 6.5 or t >= 16:
            frame = caption(frame, 'until it became you', 48, 32, True)
        return frame
    return render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', nargs='?')
    parser.add_argument('--export', metavar='VIDEO.mp4')
    args = parser.parse_args()
    render = animation(portrait(args.photo))
    if args.export:
        writer = cv2.VideoWriter(args.export, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (SIDE,SIDE))
        if not writer.isOpened():
            raise SystemExit('Could not open output video')
        try:
            for i in range(17*FPS):
                writer.write(render(i/FPS))
        finally:
            writer.release()
        return
    title = 'One Love'
    i, paused = 0, False
    while True:
        cv2.imshow(title, render(i/FPS))
        key = cv2.waitKey(1000//FPS) & 255
        if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 32:
            paused = not paused
        if key == ord('r'):
            i = 0
        elif not paused:
            i = (i+1) % (17*FPS)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()


