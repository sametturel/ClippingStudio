# AI Clipping Agent (`clipper`)

Aktif clipping kampanyalarını (Whop / Content Rewards vb.) otomatik keşfeden, yalnızca izinli kaynak videoları işleyip 9:16 dikey + yüz takipli + dinamik kelime bazlı altyazılı kliplere dönüştüren ve başlangıçta **YouTube Shorts** üzerinde yayınlayan (TikTok & Instagram Reels için genişletilebilir) production-ready Python ajanı.

---

## Mimari Özet

```
Campaign Discovery (Content Rewards + campaigns.yaml + Opportunity Scorer)
        │
        ▼
SQLite Idempotent State (campaigns, sources, clips, publications)
        │
        ▼
Source Ingestion (yt-dlp + yerel dosya desteği + 16kHz WAV çıkarımı)
        │
        ▼
Word-Level Transcription (mlx-whisper / faster-whisper + JSON cache)
        │
        ▼
AI Viral Moment Selector (Gemini / OpenAI-uyumlu / Offline Heuristic)
  + Campaign Brief Compliance Validator (süre, zorunlu hashtag, yasaklı kelime)
        │
        ▼
Single-Pass 9:16 Renderer (OpenCV Face Tracking EMA + Pillow Karaoke Pill + FFmpeg VideoToolbox)
        │
        ▼
FastAPI Review Dashboard (http://127.0.0.1:8787) ──▶ YouTubePublisher (OAuth2 Resumable)
                                                 └── TikTokPublisher / InstagramPublisher (Faz 2)
```

---

## Kurulum

```bash
# 1. Bağımlılıkları kurun (Python 3.12+ & uv)
uv sync --extra dev

# (Opsiyonel) Apple Silicon M1/M2/M3/M4 için ultra hızlı mlx-whisper:
uv sync --extra apple --extra dev

# 2. Ortam dosyasını oluşturun (varsayılan: %100 yerel Ollama — $0 API maliyeti)
cp .env.example .env
# İsteğe bağlı olarak farklı bir Ollama modeli çekebilirsiniz:
# ollama pull qwen2.5:14b   veya   ollama pull llama3.1:8b
```

---

## Hızlı Başlangıç (CLI)

```bash
# Sistem durumunu, aktif donanım encoder'ını (h264_videotoolbox) ve veritabanını kontrol edin
uv run clipper status

# Aktif kampanyaları keşfedin ve fırsat skoruna göre sıralayın
uv run clipper discover

# Manuel izinli kampanya ekleyin
uv run clipper campaign add \
  --id "podcast-01" \
  --title "Founder Stories Shorts" \
  --brand "Founder Stories" \
  --cpm 2.0 \
  --budget 12000 \
  --hashtag "#Shorts" --hashtag "#FounderStories"

# İzinli bir kaynak videoyu (YouTube URL veya yerel .mp4) işleyip 9:16 klipler üretin
uv run clipper process --campaign 1 --source "https://www.youtube.com/watch?v=..." --max-clips 3

# Çoklu Hesap, JSON CRUD & Takvim/Zamanlayıcı Kontrol Panelini açın:
uv run clipper studio
# Tarayıcı: http://127.0.0.1:8787 (data/studio/*.json üzerinde çalışır)

# Basit klip inceleme panelini açın:
uv run clipper review

# CLI üzerinden onaylayın ve YouTube Shorts'a yükleyin (önce --dry-run ile doğrulayın)
uv run clipper approve 1
uv run clipper publish --clip 1 --platform youtube --dry-run
uv run clipper publish --clip 1 --platform youtube --privacy unlisted
```

---

## YouTube Data API v3 (OAuth 2.0) Kurulumu

1. [Google Cloud Console](https://console.cloud.google.com/) üzerinde yeni bir proje oluşturun.
2. **APIs & Services → Library** menüsünden **YouTube Data API v3**'ü etkinleştirin.
3. **OAuth consent screen** → *External* seçin ve kendi Google hesabınızı **Test Users** listesine ekleyin.
4. **Credentials → Create Credentials → OAuth client ID → Desktop app** oluşturun ve JSON dosyasını `./secrets/client_secrets.json` konumuna kaydedin.
5. İlk `uv run clipper publish --clip <id> --platform youtube` komutunda tarayıcıda tek seferlik izin ekranı açılır; token `./secrets/youtube_token.json` içine kaydedilir ve sonraki yüklemelerde otomatik yenilenir.

> **Kota Koruması:** YouTube Data API `videos.insert` için günlük 100 video kotası verir. `CLIPPER_YOUTUBE_DAILY_UPLOAD_LIMIT` (varsayılan `20`) ile kanal spam koruması yerleşik olarak uygulanır.

---

## Test & Kod Kalitesi

```bash
uv run pytest
uv run ruff check src tests
```
