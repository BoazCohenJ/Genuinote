<p align="center"><img src="docs/icon-512.png" width="96" alt=""></p>

# Genuinote

**Find AI-generated songs in your own music library, locally.** A small open model listens to your files and flags tracks that sound like they came from Suno, Udio and similar services. Nothing is uploaded.

```
pip install genuinote
genuinote scan ~/Music --report report.html --m3u likely-ai.m3u
```

[Website](https://boazcohenj.github.io/Genuinote/) · [Try one song in your browser](https://boazcohenj.github.io/Genuinote/demo/) · [Model on Hugging Face](https://huggingface.co/Boazcohen/genuinote)

AI-generated tracks now show up in downloads, "free music" packs, YouTube rips and streaming playlists, often under made-up artist names. Streaming services don't offer a filter, and the detectors that exist are web services that check one song at a time. Genuinote checks a whole folder on your own machine and gives you a report, a playlist of suspects, and optional tags, so you decide what to do with them.

## What it does

- **Scans folders**: MP3, FLAC, M4A/AAC, OGG/Opus, WAV and anything else FFmpeg can read (decoding through PyAV, no FFmpeg install needed).
- **Scores each song 0-100** and gives a verdict: *likely AI*, *possibly AI* or *likely human*.
- **Writes what you need**: a self-contained HTML report, an M3U playlist of flagged songs (Navidrome, Jellyfin, Plex, foobar2000 and VLC can import it), CSV or JSON, and with `--tag` the score into the files' own tags (`GENUINOTE_AI_SCORE`, `GENUINOTE_VERDICT`) for beets, MusicBrainz Picard or smart playlists.
- **Fast and incremental**: about 2 full-length songs a second on a desktop CPU, with a cache so a rescan only looks at new or changed files.
- **Private**: the model runs on your CPU. The first run downloads it (12 MB) from Hugging Face; after that it works offline.

## How accurate is it?

Measured on 5,945 test songs it never saw during training (held out by creator or artist), plus 999 commercial CD clips from the GTZAN benchmark:

| Songs | Flagged as *likely AI* | Flagged as *likely* or *possibly* AI |
|---|---|---|
| Suno v3 (539) | 100% | 100% |
| Suno v4.5 to v5.5, 2026 (633) | 99.4% | 99.7% |
| Udio (613) | 99.8% | 100% |
| ACE-Step 1.5 (never seen in training) (800) | 78.5% | 95.8% |
| Human: Jamendo (Creative Commons) (962) | 0.0% | 0.0% |
| Human: Free Music Archive (1,399) | 0.5% | 2.5% |
| Human: commercial CD clips (GTZAN, 10 genres) (999) | 1.2% | 8.2% |

On the commercial clips, classical (3 % likely AI, 22 % likely or possibly) and reggae (5 % / 27 %) were misjudged most; the other eight genres stayed at 0-1 % *likely AI*. GTZAN was used only for this check, never for training.

Read this honestly:

- **It's a statistical guess from the sound, not proof.** Never use it to accuse an artist. A small share of human songs score high (see the human rows above), and heavily processed or lo-fi human music is the most likely to be misjudged.
- **It knows the generators it was trained on**: Suno v3 to v5.5 and Udio. The ACE-Step row shows how it does on a generator it never saw. New versions can slip past until the model is retrained.
- **Human music in training is Creative Commons music** (Jamendo and the Free Music Archive). Major-label pop with heavy mastering is less represented, so check the report before deleting anything.

## Usage

```
genuinote scan PATH... [--report FILE.html] [--m3u FILE.m3u] [--include-possible]
                       [--csv FILE] [--json FILE|-] [--tag] [--jobs N] [--no-cache]
genuinote check FILE...      # one-off check with per-clip detail
genuinote selftest           # scores two reference clips to confirm the install works
```

`--tag` changes your files (it adds two tag fields), so it's off by default. Install the tag support with `pip install "genuinote[tags]"`.

From Python:

```python
from genuinote import Detector
d = Detector()                      # downloads the model once
print(d.check_file("song.mp3"))     # {'verdict': 'likely_ai', 'score': 91, 'logit': 4.2, 'clips': [...], ...}
```

## How it works

1. Decode the song to mono at 32 kHz and take four 10-second clips spread between 10 % and 90 % of its length.
2. Turn each clip into a log-power spectrogram (1024-point STFT) and run a 1.9 M-parameter CNN on it. AI music services generate audio with neural decoders, which leave faint, regular patterns in the spectrum that human recordings don't have.
3. Average the four clip scores. The *likely AI* threshold was set so that about 0.5 % of human songs in validation cross it; *possibly AI* allows about 2 %.

Training data (all streamed from Hugging Face): Suno v3 ([humair025/suno-audio](https://huggingface.co/datasets/humair025/suno-audio)), Suno v4.5-v5.5 ([webshart/suno-various-94k](https://huggingface.co/datasets/webshart/suno-various-94k)), Udio ([blanchon/udio_dataset](https://huggingface.co/datasets/blanchon/udio_dataset)), and human music from [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) and the [Free Music Archive](https://github.com/mdeff/fma). Every training clip goes through a random MP3, AAC or Opus re-encode, so file format and bitrate can't give the answer away. The full pipeline is in [`train/`](train/) and runs on a Colab L4 GPU in a few hours: [`Genuinote_train.ipynb`](train/Genuinote_train.ipynb).

## FAQ

**Can it tell me which generator made a song?** No, only AI or not.

**Does it work on a song that's part AI (AI vocals over a real band)?** Not reliably. It was trained on fully generated songs.

**Will it flag songs that use synths, Auto-Tune or samples?** It shouldn't: those are human production tools, and the training set has plenty of electronic music. If you find a human song it gets wrong, please [open an issue](https://github.com/BoazCohenJ/Genuinote/issues) with the artist and title.

**Spotify or YouTube playlists?** Genuinote needs the audio files. It doesn't connect to streaming services.

## Build from source

```
git clone https://github.com/BoazCohenJ/Genuinote && cd Genuinote
pip install -e ".[tags]" pytest && pytest
```

## Why this exists

People keep asking for a way to filter AI-generated music. Spotify's [community idea to mark or disable AI-generated songs](https://community.spotify.com/t5/Live-Ideas/Mark-Disable-AI-Generated-Songs/idi-p/6641329) runs to 60+ pages, [Spotify's answer is that it isn't possible](https://community.spotify.com/t5/Content-Questions/How-do-I-disable-or-filter-out-AI-generated-songs/td-p/7180675), and YouTube Music listeners say they've [gone back to their own collections](https://www.androidauthority.com/youtube-music-ai-slop-recommendation-issues-3629759). Research models exist, but nothing scans a local library. Genuinote does that.

## License

Code: MIT. Model weights: Apache-2.0. The training datasets have their own licenses; see the [model card](https://huggingface.co/Boazcohen/genuinote).
