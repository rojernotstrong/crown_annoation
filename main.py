import sys
from PyQt5.QtWidgets import QApplication, QMessageBox


def main() -> int:
    app = QApplication(sys.argv)

    try:
        from app.ui.main_window import MainWindow
    except Exception as exc:
        QMessageBox.critical(
            None,
            "启动失败",
            "主窗口模块尚未完成或导入失败。\n\n"
            f"详细错误：{exc}",
        )
        return 1

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
