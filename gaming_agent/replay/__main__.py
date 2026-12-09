"""python -m replay build|sheet|run|report  (see cases.py and run.py)

  run [--variants base,options] [--games cavebots] [--limit 20] [--out data/replay_out/<name>]   starts the local llama-server if none runs (this PC) and replays the bundle"""
import sys
from pathlib import Path


def main():
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]

    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default
    if cmd == 'build':
        from replay import cases
        runs = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or not args[i - 1].startswith('--'))]
        cases.build(runs, opt('--out', cases.BUNDLE), int(opt('--per-game', 12)))
    elif cmd == 'sheet':
        from replay import cases
        cases.sheet(opt('--bundle', cases.BUNDLE), opt('--game'), int(opt('--start', 0)), int(opt('--n', 12)), opt('--out'))
    elif cmd == 'run':
        from replay import run
        v, g = opt('--variants'), opt('--games')
        run.main(variants=v.split(',') if v else None, games=g.split(',') if g else None, limit=int(opt('--limit')) if opt('--limit') else None,
                 out=opt('--out', 'data/replay_out/run'))
    elif cmd == 'report':
        from replay import run
        run.report(Path(args[0]))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
