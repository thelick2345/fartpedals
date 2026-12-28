# 屁声采样来源

全部来自 freesound.org 的公开预览音频（用于个人娱乐效果器）。
每个采样带一个 wetness 值（0=干 1=湿/拉稀），由时长、气泡感、标题估出。

| 源 id | 标题 |
|---|---|
| 61055 | fart 3 |
| 640804 | 2 part fart |
| 260961 | fart5b |
| 691977 | fart short |
| 163386 | Fart 6 |
| 840755 | Fart #005 |
| 27138 | fart5 |
| 663636 | FART SOUND 50 |
| 186574 | Wet Fart |
| 645339 | Nasty fart |
| 94989 | Bad Chili Fart |
| 777448 | WAV Fart Vegan 086 |
| 585722 | Diarrhea Sound |

要替换成自己的录音：把 wav 命名 `xxx.wav` 扔进这个目录后，用同样流程重建
`bank.npz` / `meta.json`（见 `pedals/dsp/fart.py` 的 `load_fart_bank`）。
