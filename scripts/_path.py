"""Позволяет запускать скрипты из корня репозитория без установки пакета."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
