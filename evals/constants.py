"""Constants for the evals package."""

# Base URL for all Tinfoil models
TINFOIL_BASE_URL = "https://inference.tinfoil.sh"

# Safeguard model configuration
SAFEGUARD_BASE_URL = TINFOIL_BASE_URL
SAFEGUARD_MODEL = "gpt-oss-safeguard-120b"

# Labeler model configuration (for independent ground truth labeling)
LABELER_BASE_URL = TINFOIL_BASE_URL
LABELER_MODEL = "claude-opus-4-5-20251101"

# Content truncation limits
MAX_CONTENT_LENGTH = 500
