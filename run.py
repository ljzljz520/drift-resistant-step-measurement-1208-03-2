"""命令行入口。

    python3 run.py gui          打开交互量测窗（需要图形环境）
    python3 run.py retest       打开保养复测单交互窗
    python3 run.py accept       运行全场验收
    python3 run.py retest-accept 运行保养复测验收
    python3 run.py demo         无头生成界面截图到 output/
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/workspace/.pylibs")


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "gui"
    if cmd == "gui":
        from pump_step.app import main as gui_main

        gui_main()
        return 0
    if cmd == "retest":
        from pump_step.retest_app import main as retest_main

        retest_main()
        return 0
    if cmd == "accept":
        sys.path.insert(0, "/workspace/tools")
        import acceptance

        return acceptance.main()
    if cmd == "retest-accept":
        sys.path.insert(0, "/workspace/tools")
        import retest_acceptance

        return retest_acceptance.main()
    if cmd == "retest-demo":
        sys.path.insert(0, "/workspace/tools")
        import retest_demo

        return retest_demo.main()
    if cmd == "demo":
        sys.path.insert(0, "/workspace/tools")
        import demo_headless

        return demo_headless.main()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
