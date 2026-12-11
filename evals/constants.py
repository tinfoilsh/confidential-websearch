"""Constants for the evals package."""

# Base URL for all Tinfoil models
TINFOIL_BASE_URL = "https://inference.tinfoil.sh"

# Safeguard model configuration
SAFEGUARD_BASE_URL = TINFOIL_BASE_URL
SAFEGUARD_MODEL = "decision-large"

# Probability at or above which content is flagged, matching
# InjectionThreshold in internal/safeguard/prompt_injection.go
INJECTION_THRESHOLD = 0.77

# Per-check timeout, matching safeguardRequestTimeout in internal/safeguard/parallel.go
SAFEGUARD_TIMEOUT_SECONDS = 60.0

# Retries for rate-limited or briefly unavailable safeguard calls
SAFEGUARD_MAX_RETRIES = 6

# Samples classified concurrently by run_eval.py; the safeguard model's
# rate limits make higher values mostly wait on retries
DEFAULT_WORKERS = 4

# Labeler model configuration (for independent ground truth labeling)
LABELER_BASE_URL = TINFOIL_BASE_URL
LABELER_MODEL = "claude-opus-4-5-20251101"

# Content truncation limits
MAX_CONTENT_LENGTH = 500
