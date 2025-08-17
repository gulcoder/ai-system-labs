import os
import sys

# Lägg till project_root/src i Python-path
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)
