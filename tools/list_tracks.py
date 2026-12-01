"""Print track IDs installed with SuperTuxKart (may download assets on first use)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kartrl import make_env

if __name__ == '__main__':
    env = make_env(normalize=False)
    try:
        print('\n'.join(sorted(env.unwrapped.TRACKS)))
    finally:
        env.close()
