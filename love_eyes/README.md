# One Love

A 17-second looping animation reveals a pair of eyes through "I love you" in 60 languages. Some phrases use Latin transliteration.

![Eyes made of golden lettering](love_eyes_preview.jpg)

## Run on Windows

From the repository root with Python installed, run

~~~powershell
cd love_eyes
python -m pip install -r requirements.txt
python love_portrait.py
~~~

Press Space to pause or resume, R to restart, and Esc or Q to quit.

The default animation uses eyes.png. Pass a photo for a custom square portrait or export a silent 720 x 720 MP4 at 30 fps.

~~~powershell
python love_portrait.py "photo.jpg"
python love_portrait.py --export love_eyes.mp4
~~~

The renderer uses Windows fonts including Georgia, Yu Gothic, Malgun Gothic and Microsoft YaHei.
