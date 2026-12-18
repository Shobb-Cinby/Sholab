"""Canonical multilingual language list and native built-in TTS voice catalog."""

from __future__ import annotations

from app import schemas as s

SUPPORTED_VOICE_LANGUAGES: tuple[s.VoiceLanguageDTO, ...] = (
    s.VoiceLanguageDTO(code="auto", label="自动识别 (Auto)", native_label="Auto Detect"),
    s.VoiceLanguageDTO(code="en", label="英语 (English)", native_label="English"),
    s.VoiceLanguageDTO(code="es", label="西班牙语 (Español)", native_label="Español"),
    s.VoiceLanguageDTO(code="de", label="德语 (Deutsch)", native_label="Deutsch"),
    s.VoiceLanguageDTO(code="fr", label="法语 (Français)", native_label="Français"),
    s.VoiceLanguageDTO(code="pt", label="葡萄牙语 (Português)", native_label="Português"),
    s.VoiceLanguageDTO(code="it", label="意大利语 (Italiano)", native_label="Italiano"),
    s.VoiceLanguageDTO(code="ru", label="俄语 (Русский)", native_label="Русский"),
    s.VoiceLanguageDTO(code="zh", label="中文 (普通话)", native_label="中文"),
    s.VoiceLanguageDTO(code="ja", label="日语 (日本語)", native_label="日本語"),
    s.VoiceLanguageDTO(code="ko", label="韩语 (한국어)", native_label="한국어"),
    s.VoiceLanguageDTO(code="nl", label="荷兰语 (Nederlands)", native_label="Nederlands"),
    s.VoiceLanguageDTO(code="pl", label="波兰语 (Polski)", native_label="Polski"),
)

_Q3 = ["en", "es", "de", "fr", "pt", "it", "ru", "zh", "ja", "ko"]
_V2 = ["en", "es", "de", "fr", "pt", "it", "nl", "pl", "ru", "zh", "ja", "ko"]
_OM = ["en", "es", "de", "fr", "pt", "it", "nl", "pl", "ru", "zh", "ja", "ko"]
_CV = ["zh", "en", "es", "de", "fr", "ja", "ko"]

_NATIVE_ROWS: tuple[tuple[str, str, str, str, str, str, list[str]], ...] = (
    # Qwen3-TTS (9 native speakers, 10 languages incl. EN/ES/DE/FR/PT)
    ("Vivian", "qwen3-tts", "Vivian · 明亮女声", "zh", "female", "10 语种/情感指令", _Q3),
    ("Serena", "qwen3-tts", "Serena · 温润女声", "zh", "female", "10 语种/情感指令", _Q3),
    ("Uncle_Fu", "qwen3-tts", "Uncle Fu · 沉稳男声", "zh", "male", "10 语种/旁白", _Q3),
    ("Dylan", "qwen3-tts", "Dylan · 清朗男声", "zh", "male", "10 语种/自然口语", _Q3),
    ("Eric", "qwen3-tts", "Eric · 活泼微哑男声", "zh", "male", "10 语种/富有张力", _Q3),
    ("Ryan", "qwen3-tts", "Ryan · 英文男声", "en", "male", "EN/ES/DE/FR/PT", _Q3),
    ("Aiden", "qwen3-tts", "Aiden · 美式男声", "en", "male", "EN/ES/DE/FR/PT", _Q3),
    ("Ono_Anna", "qwen3-tts", "Ono Anna · 轻快女声", "ja", "female", "JA/EN/多语种", _Q3),
    ("Sohee", "qwen3-tts", "Sohee · 温暖女声", "ko", "female", "KO/EN/多语种", _Q3),
    # VoxCPM2 (48kHz studio multilingual)
    ("default", "voxcpm2", "VoxCPM2 48kHz 默认", "auto", "neutral", "30 语种 · 48kHz", _V2),
    # OmniVoice (600+ languages)
    ("default", "omnivoice", "OmniVoice 600+ 默认", "auto", "neutral", "600+ 语种自动", _OM),
    # Kokoro-82M (EN-US, EN-GB, ES, FR, PT-BR, IT, ZH, JA)
    ("af_heart", "kokoro-82m", "Heart (EN-US 女)", "en", "female", "美式英语默认", ["en"]),
    ("af_bella", "kokoro-82m", "Bella (EN-US 女)", "en", "female", "美式自然女声", ["en"]),
    ("af_nicole", "kokoro-82m", "Nicole (EN-US 女)", "en", "female", "美式柔美低语", ["en"]),
    ("am_adam", "kokoro-82m", "Adam (EN-US 男)", "en", "male", "美式浑厚男声", ["en"]),
    ("am_michael", "kokoro-82m", "Michael (EN-US 男)", "en", "male", "美式新闻播音", ["en"]),
    ("bf_emma", "kokoro-82m", "Emma (EN-GB 女)", "en", "female", "英式优雅女声", ["en"]),
    ("bf_isabella", "kokoro-82m", "Isabella (EN-GB 女)", "en", "female", "英式知性女声", ["en"]),
    ("bm_george", "kokoro-82m", "George (EN-GB 男)", "en", "male", "英式绅士男声", ["en"]),
    ("ef_dora", "kokoro-82m", "Dora (Español 女)", "es", "female", "西班牙语女声", ["es"]),
    ("em_alex", "kokoro-82m", "Alex (Español 男)", "es", "male", "西班牙语男声", ["es"]),
    ("em_santa", "kokoro-82m", "Santa (Español 男)", "es", "male", "西班牙低沉男声", ["es"]),
    ("ff_siwis", "kokoro-82m", "Siwis (Français 女)", "fr", "female", "法语原生女声", ["fr"]),
    ("pf_dora", "kokoro-82m", "Dora (Português 女)", "pt", "female", "巴西葡语女声", ["pt"]),
    ("pm_alex", "kokoro-82m", "Alex (Português 男)", "pt", "male", "巴西葡语男声", ["pt"]),
    ("if_sara", "kokoro-82m", "Sara (Italiano 女)", "it", "female", "意大利语女声", ["it"]),
    ("im_nicola", "kokoro-82m", "Nicola (Italiano 男)", "it", "male", "意大利语男声", ["it"]),
    ("zf_xiaoxiao", "kokoro-82m", "晓晓 (中文女)", "zh", "female", "普通话女声", ["zh"]),
    ("zf_xiaobei", "kokoro-82m", "晓北 (中文女)", "zh", "female", "普通话亲切女", ["zh"]),
    ("zm_yunxi", "kokoro-82m", "云希 (中文男)", "zh", "male", "普通话青年男", ["zh"]),
    ("zm_yunjian", "kokoro-82m", "云健 (中文男)", "zh", "male", "普通话稳重男", ["zh"]),
    ("jf_alpha", "kokoro-82m", "Alpha (日本語 女)", "ja", "female", "日语女声", ["ja"]),
    ("jm_kumo", "kokoro-82m", "Kumo (日本語 男)", "ja", "male", "日语男声", ["ja"]),
    # Legacy / additional engines
    ("default", "indextts-2.5", "IndexTTS 2.5", "zh", "neutral", "中英情感/多音字", ["zh", "en"]),
    ("中文女", "fun-cosyvoice3-0.5b", "CosyVoice3 中文女", "zh", "female", "指令控制", _CV),
    ("default", "gpt-sovits-v5", "GPT-SoVITS V5", "zh", "neutral", "参考克隆", ["zh", "en"]),
)

NATIVE_VOICES: tuple[s.NativeVoiceDTO, ...] = tuple(
    s.NativeVoiceDTO(
        id=vid, model=mdl, name=name, language=lang, gender=gender,
        description=desc, languages=list(langs),
    )
    for vid, mdl, name, lang, gender, desc, langs in _NATIVE_ROWS
)


def list_native_voices(
    *, model_id: str | None = None, language: str | None = None
) -> list[s.NativeVoiceDTO]:
    """Return built-in native voices filtered optionally by model_id or language."""
    norm_model = (model_id or "").strip().lower()
    if norm_model in ("voxcpm2-2b-48khz-tts", "voxcpm"):
        norm_model = "voxcpm2"
    elif norm_model in ("omnivoice-0.6b-fp16", "omnivoice-cpp-gguf-q8"):
        norm_model = "omnivoice"
    elif norm_model in ("indextts2", "indextts"):
        norm_model = "indextts-2.5"
    norm_lang = (language or "").strip().lower()
    out: list[s.NativeVoiceDTO] = []
    for item in NATIVE_VOICES:
        if norm_model and item.model != norm_model:
            continue
        if (
            norm_lang
            and norm_lang != "auto"
            and item.language != norm_lang
            and norm_lang not in item.languages
        ):
            continue
        out.append(item.model_copy(deep=True))
    return out
