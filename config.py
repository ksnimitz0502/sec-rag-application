"""
Configuration Loader for SEC RAG Application
============================================

Loads environment variables from .env file for secure credential management.

Usage:
    from config import get_sec_email, get_hf_token
    
    email = get_sec_email()
    token = get_hf_token()  # Optional
"""

import os
from pathlib import Path
from typing import Optional

# Try to load dotenv if available
try:
    from dotenv import load_dotenv
    # Load .env file from project root
    env_path = Path(__file__).parent / '.env'
    load_dotenv(dotenv_path=env_path)
    _DOTENV_AVAILABLE = True
except ImportError:
    _DOTENV_AVAILABLE = False


def get_sec_email() -> Optional[str]:
    """
    Get SEC EDGAR email from environment.
    
    Returns:
        Email string or None if not set
    """
    return os.getenv('SEC_EDGAR_EMAIL')


def get_hf_token() -> Optional[str]:
    """
    Get HuggingFace API token from environment.
    
    Returns:
        Token string or None if not set
        
    Note:
        Only needed for private/gated models or higher rate limits.
        Public models (like BAAI/bge-base-en-v1.5) work without token.
    """
    return os.getenv('HUGGINGFACE_TOKEN')


def get_openai_key() -> Optional[str]:
    """
    Get OpenAI API key from environment (for future use).
    
    Returns:
        API key string or None if not set
    """
    return os.getenv('OPENAI_API_KEY')


def validate_config() -> dict:
    """
    Validate that required environment variables are set.
    
    Returns:
        Dictionary with validation results
    """
    results = {
        'dotenv_available': _DOTENV_AVAILABLE,
        'sec_email': get_sec_email() is not None,
        'hf_token': get_hf_token() is not None,
        'openai_key': get_openai_key() is not None,
    }
    
    return results


if __name__ == "__main__":
    # Test configuration loading
    print("=" * 60)
    print("SEC RAG Configuration Check")
    print("=" * 60)
    
    results = validate_config()
    
    print(f"\n✓ python-dotenv available: {results['dotenv_available']}")
    print(f"✓ SEC_EDGAR_EMAIL set:     {results['sec_email']}")
    print(f"  HuggingFace token set:   {results['hf_token']} (optional)")
    print(f"  OpenAI key set:          {results['openai_key']} (optional)")
    
    if results['sec_email']:
        email = get_sec_email()
        print(f"\nSEC EDGAR Email: {email}")
    else:
        print("\n⚠️  SEC_EDGAR_EMAIL not set!")
        print("   Set in .env file or environment variable")
    
    print("\n" + "=" * 60)
