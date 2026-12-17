"""
Multi-provider LLM loader with automatic fallback.

.env settings:
    LLM_PROVIDER=groq            # first choice: groq | mistral | gemini | grok
    GROQ_API_KEY=...             # free tier: console.groq.com
    GOOGLE_API_KEY=...           # free tier: aistudio.google.com/apikey
    MISTRAL_API_KEY=...
    XAI_API_KEY=...              # Grok (paid)

Optional model overrides (if a provider retires a model):
    GROQ_MODEL, GEMINI_MODEL, MISTRAL_MODEL, GROK_MODEL
"""
import os


def _mistral(t):
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(
        model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=t,
    )


def _groq(t):
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=t,
    )


def _gemini(t):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=t,
    )


def _grok(t):
    from langchain_xai import ChatXAI
    return ChatXAI(
        model=os.getenv("GROK_MODEL", "grok-3-mini"),
        xai_api_key=os.getenv("XAI_API_KEY"),
        temperature=t,
    )


# provider name -> (env var holding its key, builder)
PROVIDERS = {
    "groq":    ("GROQ_API_KEY", _groq),
    "gemini":  ("GOOGLE_API_KEY", _gemini),
    "mistral": ("MISTRAL_API_KEY", _mistral),
    "grok":    ("XAI_API_KEY", _grok),
}


def get_llm(temperature: float = 0.2):
    """Return the preferred LLM; other providers with keys act as fallbacks."""
    preferred = os.getenv("LLM_PROVIDER", "groq").lower()
    order = [preferred] + [p for p in PROVIDERS if p != preferred]

    models = []
    for name in order:
        key_var, builder = PROVIDERS.get(name, (None, None))
        if not builder or not os.getenv(key_var):
            continue  # no key -> skip
        try:
            models.append(builder(temperature))
        except ImportError:
            print(f"[llm] Package for '{name}' is not installed, skipping.")

    if not models:
        raise RuntimeError(
            "No LLM available. Add at least one API key to .env "
            "(GROQ_API_KEY, GOOGLE_API_KEY, MISTRAL_API_KEY or XAI_API_KEY) "
            "and install its package."
        )

    primary, *fallbacks = models
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
