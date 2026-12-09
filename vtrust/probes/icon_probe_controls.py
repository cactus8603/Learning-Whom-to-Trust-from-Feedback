"""Re-run the image-report control conditions for medical/sports with alternative icons (Appendix G).

Patches run_volatile.icon with variants from icon_probe.VARIANTS, then runs run_controls.py.
Usage: python -m vtrust.probes.icon_probe_controls --medical <variant> --sports <variant> [--script volatile] -- <run_controls.py or run_volatile.py arguments>
       (variant names as in icon_probe.VARIANTS; 'v3_strip' / 'v3_trophy_x' are the original icons)
"""
import argparse
import sys

from vtrust.probes import icon_probe
from vtrust.runners import run_volatile

argv = sys.argv[1:]
head, tail = (argv[:argv.index('--')], argv[argv.index('--') + 1:]) if '--' in argv else (argv, [])
ap = argparse.ArgumentParser(description='Run run_controls.py (or run_volatile.py) with alternative medical/sports icons.',
                             epilog='Arguments after -- are passed to the runner.')
ap.add_argument('--medical', default='v3_strip', choices=sorted(icon_probe.VARIANTS['medical']))
ap.add_argument('--sports', default='v3_trophy_x', choices=sorted(icon_probe.VARIANTS['sports']))
ap.add_argument('--script', default='controls', choices=['controls', 'volatile'])
a = ap.parse_args(head)
sys.argv = [sys.argv[0]] + tail
NEW = {'medical': icon_probe.VARIANTS['medical'][a.medical], 'sports': icon_probe.VARIANTS['sports'][a.sports]}
orig = run_volatile.icon
run_volatile.icon = lambda dom, lab, P: NEW[dom](lab, P) if dom in NEW else orig(dom, lab, P)
print(f'icons: medical={a.medical} sports={a.sports}', flush=True)
if a.script == 'volatile':
    run_volatile.main()
else:
    from vtrust.runners import run_controls
    run_controls.main()
