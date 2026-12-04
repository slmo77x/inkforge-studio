DARK_STUDIO_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #070B10;
    color: #D4E6EE;
    font-family: "Inter", "Segoe UI", "DejaVu Sans", sans-serif;
    font-size: 12px;
}

QFrame#ControlPanel, QFrame#HeaderBar, QFrame#StatusFooter {
    background-color: #0B1118;
    border: 1px solid #162430;
    border-radius: 6px;
}

QLabel#AppTitle {
    color: #8BE9F7;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 4px;
}

QLabel#StageBadge {
    color: #96F0FC;
    background-color: #0E222E;
    border: 1px solid #1C4B5E;
    border-radius: 4px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
}

QLabel#SectionHeading {
    color: #6B8D9E;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    padding-top: 6px;
}

QLabel#MetaLabel {
    color: #7FA3B5;
    font-size: 11px;
}

QPushButton {
    background-color: #111C26;
    color: #D7ECF4;
    border: 1px solid #1F3545;
    border-radius: 5px;
    padding: 7px 12px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #162735;
    border-color: #2B5A70;
    color: #EFFCFF;
}

QPushButton:pressed {
    background-color: #0D1922;
}

QPushButton:disabled {
    background-color: #0B1016;
    color: #465B66;
    border-color: #141E26;
}

QPushButton#PrimaryButton {
    background-color: #114A5E;
    border: 1px solid #268CA8;
    color: #E8FCFF;
}

QPushButton#PrimaryButton:hover {
    background-color: #166078;
    border-color: #42C5DF;
}

QPushButton#PrimaryButton:disabled {
    background-color: #0C232D;
    border-color: #153845;
    color: #4D6D7A;
}

QComboBox, QLineEdit {
    background-color: #0E1720;
    color: #DFF5FC;
    border: 1px solid #1E3444;
    border-radius: 4px;
    padding: 5px 8px;
}

QComboBox:hover, QLineEdit:focus {
    border-color: #2D7D96;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #0E1720;
    color: #DFF5FC;
    selection-background-color: #144A5E;
    border: 1px solid #1E3444;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #162633;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #27A8C2;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #7DE7F7;
    border: 1px solid #0B2530;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QProgressBar {
    background-color: #0D161F;
    border: 1px solid #1A2F3E;
    border-radius: 4px;
    text-align: center;
    color: #B4EBF5;
    font-size: 11px;
    font-weight: 600;
    height: 18px;
}

QProgressBar::chunk {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #0F5A70,
        stop: 0.6 #1F9EB8,
        stop: 1 #6BE3F5
    );
    border-radius: 3px;
}

QListWidget#StageList {
    background-color: #090E14;
    border: 1px solid #162430;
    border-radius: 4px;
    outline: none;
    padding: 4px;
}

QListWidget#StageList::item {
    padding: 5px 6px;
    border-radius: 3px;
    color: #5E7D8C;
    font-size: 10px;
}

QListWidget#StageList::item:selected {
    background-color: #0E2B38;
    color: #93EFFC;
    font-weight: 600;
}
"""
