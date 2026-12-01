"""Project-wide settings. Change things here, not inside the scripts."""

TRACK = "lighthouse"        # main training track (AI lap ~37 s)
TEST_TRACK = "zengarden"    # unseen track for the generalization test (stretch goal)
NUM_KART = 1                # 1 = time trial (no opponents)
LAPS = 1
STEP_SECONDS = 0.1          # one env step = 0.1 s of game time (pystk2 default)
STUCK_STEPS = 50            # end the episode if no new progress for 50 steps (5 s)
OBS_STATS = "data/obs_stats.npz"
DEMOS = "data/demos.npz"
