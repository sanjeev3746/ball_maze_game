import sys
import os
import warnings
import csv
from datetime import datetime

# Suppress all warnings and verbose output from libraries
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations to reduce logs

import cv2
import numpy as np
import mediapipe as mp
import threading
from scipy.spatial.transform import Rotation as Rscipy
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QGraphicsScene,
    QGraphicsView, QGraphicsEllipseItem, QGraphicsRectItem,
    QStackedWidget, QTextEdit, QFrame, QGraphicsDropShadowEffect,
    QScrollArea, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer, QPointF, QPropertyAnimation, QEasingCurve, QRect, QRectF, pyqtSignal
from PyQt5.QtGui import QFont, QLinearGradient, QBrush, QColor, QPalette, QPainter, QRadialGradient, QPixmap


class ExponentialMovingAverage:
    """Smooth hand tracking data to reduce jitter"""
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.value = None
    
    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value


class WelcomeScreen(QWidget):
    """Welcome screen shown when game starts"""
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        # Main container
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Create central card widget
        card = QWidget()
        card.setObjectName("card")
        card.setMaximumWidth(700)
        card.setMinimumWidth(600)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(30)
        card_layout.setContentsMargins(50, 60, 50, 60)
        
        # Game Title with gradient effect
        title = QLabel("BALL MAZE GAME")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial Black", 38, QFont.Bold))
        title.setStyleSheet("""
            QLabel {
                color: #1e3a8a;
                background: transparent;
                letter-spacing: 4px;
                padding: 20px;
            }
        """)
        card_layout.addWidget(title)
        
        # Subtitle
        subtitle = QLabel("An Interactive Hand, Eye & Head Tracking Game")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Segoe UI", 15))
        subtitle.setStyleSheet("""
            QLabel {
                color: #374151;
                background: transparent;
                padding: 5px;
                font-style: italic;
            }
        """)
        card_layout.addWidget(subtitle)
        
        card_layout.addSpacing(20)
        
        # Welcome message
        welcome_msg = QLabel()
        welcome_msg.setWordWrap(True)
        welcome_msg.setAlignment(Qt.AlignCenter)
        welcome_msg.setText("""<div style='text-align: center; line-height: 1.8; color: #1f2937;'>
<p style='margin: 12px 0; font-size: 14px;'><b>Welcome to Ball Maze Game!</b></p>
<p style='margin: 10px 0; font-size: 13px;'>Navigate through challenging mazes using advanced tracking technology.</p>
<p style='margin: 10px 0; font-size: 13px;'>Choose between <b>Hand Tracking</b> or <b>Eye Tracking</b> or <b>Head Tracking</b> for ball movement.</p>
<p style='margin: 10px 0; font-size: 13px;'>Test your skills across multiple difficulty levels!</p>
</div>""")
        welcome_msg.setStyleSheet("""
            QLabel {
                background: transparent;
                padding: 15px;
            }
        """)
        card_layout.addWidget(welcome_msg)
        
        card_layout.addSpacing(20)
        
        # Start Button
        start_btn = QPushButton("🎮 START GAME")
        start_btn.setFont(QFont("Arial", 18, QFont.Bold))
        start_btn.setMinimumHeight(80)
        start_btn.setCursor(Qt.PointingHandCursor)
        start_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #667eea,
                                          stop: 0.5 #764ba2,
                                          stop: 1 #8B5CF6);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 25px;
                padding: 20px 50px;
                font-weight: bold;
                letter-spacing: 2px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #7c8efc,
                                          stop: 0.5 #8a5dba,
                                          stop: 1 #9d70ff);
                border: 3px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #5567d8,
                                          stop: 0.5 #653a90,
                                          stop: 1 #7a4de4);
                padding: 22px 50px 18px 50px;
            }
        """)
        start_shadow = QGraphicsDropShadowEffect()
        start_shadow.setBlurRadius(25)
        start_shadow.setColor(QColor(102, 126, 234, 180))
        start_shadow.setOffset(0, 5)
        start_btn.setGraphicsEffect(start_shadow)
        start_btn.clicked.connect(self.start_game)
        card_layout.addWidget(start_btn)
        
        card_layout.addSpacing(10)
        
        # Features list
        features = QLabel("✨ Features: Multi-level gameplay • Real-time tracking • Smooth controls")
        features.setAlignment(Qt.AlignCenter)
        features.setFont(QFont("Segoe UI", 10))
        features.setStyleSheet("""
            QLabel {
                color: #666666;
                background: transparent;
                padding: 5px;
            }
        """)
        card_layout.addWidget(features)
        
        # Style the card with frosted glass effect - soft lavender to light blue gradient
        card.setStyleSheet("""
            QWidget#card {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 rgba(243, 232, 255, 0.95),
                                          stop: 0.3 rgba(237, 233, 254, 0.93),
                                          stop: 0.7 rgba(224, 242, 254, 0.92),
                                          stop: 1 rgba(219, 234, 254, 0.94));
                border: 2px solid rgba(167, 139, 250, 0.3);
                border-radius: 30px;
            }
        """)
        
        # Add card shadow
        card_shadow = QGraphicsDropShadowEffect()
        card_shadow.setBlurRadius(40)
        card_shadow.setColor(QColor(0, 0, 0, 100))
        card_shadow.setOffset(0, 10)
        card.setGraphicsEffect(card_shadow)
        
        # Center the card in the screen
        center_layout = QHBoxLayout()
        center_layout.addStretch()
        center_layout.addWidget(card)
        center_layout.addStretch()
        
        vertical_center = QVBoxLayout()
        vertical_center.addStretch()
        vertical_center.addLayout(center_layout)
        vertical_center.addStretch()
        
        main_layout.addLayout(vertical_center)
        self.setLayout(main_layout)

        # Modern purple and blue gradient background
        self.setStyleSheet("""
            WelcomeScreen {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #667eea,
                                          stop: 0.2 #764ba2,
                                          stop: 0.4 #8B5CF6,
                                          stop: 0.6 #A78BFA,
                                          stop: 0.8 #6366F1,
                                          stop: 1 #4F46E5);
            }
        """)

    def start_game(self):
        """Navigate to control mode selection"""
        self.main_window.show_control_mode_selection()


class ControlModeScreen(QWidget):
    """Screen to select control mode: Hand Tracking or Eye Tracking"""
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        # Main container
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Create central card widget
        card = QWidget()
        card.setObjectName("card")
        card.setMaximumWidth(650)
        card.setMinimumWidth(550)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(25)
        card_layout.setContentsMargins(40, 40, 40, 40)
        
        # Title
        title = QLabel("CHOOSE CONTROL MODE")
        title.setAlignment(Qt.AlignCenter)
        title.setWordWrap(True)
        title.setFont(QFont("Arial Black", 22, QFont.Bold))
        title.setStyleSheet("""
            QLabel {
                color: #1a237e;
                background: transparent;
                letter-spacing: 1px;
                padding: 10px;
            }
        """)
        card_layout.addWidget(title)
        
        # Subtitle
        subtitle = QLabel("Select how you want to play the maze game")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Segoe UI", 12))
        subtitle.setStyleSheet("""
            QLabel {
                color: #1a1a1a;
                background: transparent;
                padding: 5px;
            }
        """)
        card_layout.addWidget(subtitle)
        
        card_layout.addSpacing(20)
        
        # Hand Tracking Button
        hand_btn = QPushButton("🖐️ HAND TRACKING")
        hand_btn.setFont(QFont("Arial", 16, QFont.Bold))
        hand_btn.setMinimumHeight(70)
        hand_btn.setCursor(Qt.PointingHandCursor)
        hand_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #667eea,
                                          stop: 0.5 #764ba2,
                                          stop: 1 #8B5CF6);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 25px;
                padding: 15px 40px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #7c8efc,
                                          stop: 0.5 #8a5dba,
                                          stop: 1 #9d70ff);
                border: 3px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #5567d8,
                                          stop: 0.5 #653a90,
                                          stop: 1 #7a4de4);
                padding: 17px 40px 13px 40px;
            }
        """)
        hand_shadow = QGraphicsDropShadowEffect()
        hand_shadow.setBlurRadius(20)
        hand_shadow.setColor(QColor(102, 126, 234, 150))
        hand_shadow.setOffset(0, 4)
        hand_btn.setGraphicsEffect(hand_shadow)
        hand_btn.clicked.connect(lambda: self.select_mode('hand'))
        card_layout.addWidget(hand_btn)
        
        # Hand tracking description
        hand_desc = QLabel("Control the ball by moving your hand in front of the camera.")
        hand_desc.setWordWrap(True)
        hand_desc.setAlignment(Qt.AlignCenter)
        hand_desc.setFont(QFont("Segoe UI", 10))
        hand_desc.setStyleSheet("""
            QLabel {
                color: #1a1a1a;
                background: transparent;
                padding: 5px;
            }
        """)
        card_layout.addWidget(hand_desc)
        
        card_layout.addSpacing(15)
        
        # Eye Tracking Button
        eye_btn = QPushButton("👁️ EYE TRACKING")
        eye_btn.setFont(QFont("Arial", 16, QFont.Bold))
        eye_btn.setMinimumHeight(70)
        eye_btn.setCursor(Qt.PointingHandCursor)
        eye_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #11998e,
                                          stop: 0.5 #38ef7d,
                                          stop: 1 #10B981);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 25px;
                padding: 15px 40px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #1db19e,
                                          stop: 0.5 #4fff91,
                                          stop: 1 #34D399);
                border: 3px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #0e8878,
                                          stop: 0.5 #30dd69,
                                          stop: 1 #059669);
                padding: 17px 40px 13px 40px;
            }
        """)
        eye_shadow = QGraphicsDropShadowEffect()
        eye_shadow.setBlurRadius(20)
        eye_shadow.setColor(QColor(16, 185, 129, 150))
        eye_shadow.setOffset(0, 4)
        eye_btn.setGraphicsEffect(eye_shadow)
        eye_btn.clicked.connect(lambda: self.select_mode('eye'))
        card_layout.addWidget(eye_btn)
        
        # Eye tracking description
        eye_desc = QLabel("Control the ball by looking around. Requires calibration before playing.")
        eye_desc.setWordWrap(True)
        eye_desc.setAlignment(Qt.AlignCenter)
        eye_desc.setFont(QFont("Segoe UI", 10))
        eye_desc.setStyleSheet("""
            QLabel {
                color: #1a1a1a;
                background: transparent;
                padding: 5px;
            }
        """)
        card_layout.addWidget(eye_desc)
        
        card_layout.addSpacing(15)
        
        # Head Tracking Button
        head_btn = QPushButton("🔄 HEAD TRACKING")
        head_btn.setFont(QFont("Arial", 16, QFont.Bold))
        head_btn.setMinimumHeight(70)
        head_btn.setCursor(Qt.PointingHandCursor)
        head_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #f093fb,
                                          stop: 0.5 #f5576c,
                                          stop: 1 #F97316);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 25px;
                padding: 15px 40px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #ffa9ff,
                                          stop: 0.5 #ff6f7e,
                                          stop: 1 #FB923C);
                border: 3px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #d97de9,
                                          stop: 0.5 #e0455a,
                                          stop: 1 #EA580C);
                padding: 17px 40px 13px 40px;
            }
        """)
        head_shadow = QGraphicsDropShadowEffect()
        head_shadow.setBlurRadius(20)
        head_shadow.setColor(QColor(249, 115, 22, 150))
        head_shadow.setOffset(0, 4)
        head_btn.setGraphicsEffect(head_shadow)
        head_btn.clicked.connect(lambda: self.select_mode('head'))
        card_layout.addWidget(head_btn)
        
        # Head tracking description
        head_desc = QLabel("Control the ball by turning your head up, down, and sideways.")
        head_desc.setWordWrap(True)
        head_desc.setAlignment(Qt.AlignCenter)
        head_desc.setFont(QFont("Segoe UI", 10))
        head_desc.setStyleSheet("""
            QLabel {
                color: #1a1a1a;
                background: transparent;
                padding: 5px;
            }
        """)
        card_layout.addWidget(head_desc)
        
        card_layout.addSpacing(20)
        
        # Back Button
        back_btn = QPushButton("⬅️ Back to Welcome")
        back_btn.setFont(QFont("Segoe UI", 12))
        back_btn.setMinimumHeight(45)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.setStyleSheet("""
            QPushButton {
                background: rgba(255, 255, 255, 0.3);
                color: #1a237e;
                border: 2px solid rgba(26, 35, 126, 0.3);
                border-radius: 20px;
                padding: 10px 25px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: rgba(255, 255, 255, 0.5);
                border: 2px solid rgba(26, 35, 126, 0.5);
            }
            QPushButton:pressed {
                background: rgba(255, 255, 255, 0.2);
                padding: 12px 25px 8px 25px;
            }
        """)
        back_btn.clicked.connect(self.go_back)
        card_layout.addWidget(back_btn)
        
        # Style the card with frosted glass effect
        card.setStyleSheet("""
            QWidget#card {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 rgba(255, 255, 255, 0.98),
                                          stop: 0.3 rgba(255, 255, 255, 0.96),
                                          stop: 0.7 rgba(245, 250, 255, 0.94),
                                          stop: 1 rgba(240, 248, 255, 0.97));
                border: 2px solid rgba(255, 255, 255, 0.5);
                border-radius: 30px;
            }
        """)
        
        # Add card shadow
        card_shadow = QGraphicsDropShadowEffect()
        card_shadow.setBlurRadius(40)
        card_shadow.setColor(QColor(0, 0, 0, 100))
        card_shadow.setOffset(0, 10)
        card.setGraphicsEffect(card_shadow)
        
        # Center the card in the screen
        center_layout = QHBoxLayout()
        center_layout.addStretch()
        center_layout.addWidget(card)
        center_layout.addStretch()
        
        vertical_center = QVBoxLayout()
        vertical_center.addStretch()
        vertical_center.addLayout(center_layout)
        vertical_center.addStretch()
        
        main_layout.addLayout(vertical_center)
        self.setLayout(main_layout)

        # Ocean/underwater gradient background
        self.setStyleSheet("""
            ControlModeScreen {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #0a4d68,
                                          stop: 0.3 #088395,
                                          stop: 0.6 #05bfdb,
                                          stop: 1 #00d9ff);
            }
        """)

    def select_mode(self, mode):
        """Handle mode selection"""
        self.main_window.show_rules_screen(mode)
    
    def go_back(self):
        """Return to welcome screen"""
        self.main_window.show_welcome_screen()


class StartScreen(QWidget):
    def __init__(self, main_window, control_mode='hand'):
        super().__init__()
        self.main_window = main_window
        self.control_mode = control_mode
        self.init_ui()

    def init_ui(self):
        # Main container
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Create central card widget
        card = QWidget()
        card.setObjectName("card")
        card.setMaximumWidth(500)
        card.setMinimumWidth(400)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(20)
        card_layout.setContentsMargins(40, 40, 40, 40)
        
        # Decorative hand icon/title area
        title_area = QLabel()
        title_area.setAlignment(Qt.AlignCenter)
        title_area.setPixmap(QPixmap())  # Placeholder for ball/hand icon
        title_area.setText("🎮")
        title_area.setFont(QFont("Segoe UI", 80))
        title_area.setStyleSheet("""
            QLabel {
                color: rgba(255, 255, 255, 0.9);
                background: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.8,
                                          fx: 0.5, fy: 0.5,
                                          stop: 0 rgba(102, 126, 234, 0.3),
                                          stop: 0.5 rgba(102, 126, 234, 0.15),
                                          stop: 1 rgba(102, 126, 234, 0));
                border-radius: 80px;
                min-height: 160px;
                max-height: 160px;
            }
        """)
        card_layout.addWidget(title_area)
        
        # RULES header
        rules_header = QLabel("RULES")
        rules_header.setAlignment(Qt.AlignCenter)
        rules_header.setFont(QFont("Arial Black", 24, QFont.Bold))
        rules_header.setStyleSheet("""
            QLabel {
                color: #1a237e;
                background: transparent;
                letter-spacing: 2px;
                padding: 5px;
            }
        """)
        card_layout.addWidget(rules_header)
        
        # Rules text content - dynamic based on control mode
        rules_text = QLabel()
        rules_text.setWordWrap(True)
        rules_text.setAlignment(Qt.AlignCenter)
        rules_text.setFont(QFont("Segoe UI", 11))
        
        if self.control_mode == 'hand':
            rules_text.setText("""<div style='text-align: center; line-height: 1.6; color: #1a1a1a;'>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 13px;'><b>Use your hand gestures to navigate through the maze!</b></p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🖐️ <b>Open Hand</b> - Move to control the ball</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬆️ <b>Move Up</b> - Raise your hand</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬇️ <b>Move Down</b> - Lower your hand</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬅️➡️ <b>Left/Right</b> - Move hand sideways</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>✊ <b>Fist</b> - Pause the ball</p>
<p style='margin: 8px 0; margin-top: 15px; color: #0d7a3f; font-size: 15px;'><b>🎯 Reach the green goal to win!</b></p>
</div>""")
        elif self.control_mode == 'eye':
            rules_text.setText("""<div style='text-align: center; line-height: 1.6; color: #1a1a1a;'>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 13px;'><b>Use your eye movements to navigate through the maze!</b></p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>👁️ <b>Look Around</b> - Ball follows your gaze</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🔴 <b>Press L</b> - Lock left eye sphere (Step 1)</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🟢 <b>Press R</b> - Lock right eye sphere (Step 2)</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🎯 <b>Press S</b> - Calibrate center position</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⌨️ <b>Press ESC</b> - Exit camera view</p>
<p style='margin: 8px 0; margin-top: 15px; color: #0d7a3f; font-size: 15px;'><b>🎯 Look at the green goal to win!</b></p>
</div>""")
        else:  # head tracking
            rules_text.setText("""<div style='text-align: center; line-height: 1.6; color: #1a1a1a;'>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 13px;'><b>Use your head rotation to navigate through the maze!</b></p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🔄 <b>Turn Head</b> - Ball follows your head direction</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬆️ <b>Turn Up</b> - Ball moves up</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬇️ <b>Turn Down</b> - Ball moves down</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⬅️➡️ <b>Turn Left/Right</b> - Ball moves sideways</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>🎯 <b>Press C</b> - Calibrate neutral position (optional)</p>
<p style='margin: 8px 0; color: #1a1a1a; font-size: 12px;'>⌨️ <b>Press ESC</b> - Exit camera view</p>
<p style='margin: 8px 0; margin-top: 15px; color: #0d7a3f; font-size: 15px;'><b>🎯 Turn to the green goal to win!</b></p>
</div>""")
        
        rules_text.setStyleSheet("""
            QLabel {
                background: transparent;
                color: #1a1a1a;
                padding: 10px;
            }
        """)
        card_layout.addWidget(rules_text)
        
        # Start button (styled like EXIT in image)
        start_btn = QPushButton("START")
        start_btn.setFont(QFont("Arial", 14, QFont.Bold))
        start_btn.setMinimumHeight(50)
        start_btn.setCursor(Qt.PointingHandCursor)
        start_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #4fc3f7,
                                          stop: 0.5 #0288d1,
                                          stop: 1 #01579b);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 25px;
                padding: 10px 40px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #6dd5fa,
                                          stop: 0.5 #29b6f6,
                                          stop: 1 #0277bd);
                border: 3px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #0288d1,
                                          stop: 0.5 #01579b,
                                          stop: 1 #014a7d);
                padding: 12px 40px 8px 40px;
            }
        """)
        start_shadow = QGraphicsDropShadowEffect()
        start_shadow.setBlurRadius(20)
        start_shadow.setColor(QColor(79, 195, 247, 150))
        start_shadow.setOffset(0, 4)
        start_btn.setGraphicsEffect(start_shadow)
        start_btn.clicked.connect(self.start_game)
        card_layout.addWidget(start_btn)
        
        # Back button
        back_btn = QPushButton("← BACK")
        back_btn.setFont(QFont("Arial", 12, QFont.Bold))
        back_btn.setMinimumHeight(45)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #95a5a6,
                                          stop: 0.5 #7f8c8d,
                                          stop: 1 #5d6d7e);
                color: white;
                border: 2px solid rgba(255, 255, 255, 0.3);
                border-radius: 20px;
                padding: 8px 30px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #a5b5b6,
                                          stop: 0.5 #8f9c9d,
                                          stop: 1 #6d7d8e);
                border: 2px solid rgba(255, 255, 255, 0.5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #7f8c8d,
                                          stop: 0.5 #6d7d7e,
                                          stop: 1 #4d5d6e);
                padding: 10px 30px 6px 30px;
            }
        """)
        back_btn.clicked.connect(self.go_back)
        card_layout.addWidget(back_btn)
        
        # Bottom hint text
        # hint_text = QLabel("Flip the card")
        # hint_text.setAlignment(Qt.AlignCenter)
        # hint_text.setFont(QFont("Segoe UI", 12, QFont.StyleItalic))
        # hint_text.setStyleSheet("""
        #     QLabel {
        #         color: rgba(52, 73, 94, 0.7);
        #         background: transparent;
        #         padding: 10px;
        #     }
        # """)
        # card_layout.addWidget(hint_text)
        
        # Style the card with frosted glass effect
        card.setStyleSheet("""
            QWidget#card {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 rgba(255, 255, 255, 0.98),
                                          stop: 0.3 rgba(255, 255, 255, 0.96),
                                          stop: 0.7 rgba(245, 250, 255, 0.94),
                                          stop: 1 rgba(240, 248, 255, 0.97));
                border: 2px solid rgba(255, 255, 255, 0.5);
                border-radius: 30px;
            }
        """)
        
        # Add card shadow
        card_shadow = QGraphicsDropShadowEffect()
        card_shadow.setBlurRadius(40)
        card_shadow.setColor(QColor(0, 0, 0, 100))
        card_shadow.setOffset(0, 10)
        card.setGraphicsEffect(card_shadow)
        
        # Center the card in the screen
        center_layout = QHBoxLayout()
        center_layout.addStretch()
        center_layout.addWidget(card)
        center_layout.addStretch()
        
        vertical_center = QVBoxLayout()
        vertical_center.addStretch()
        vertical_center.addLayout(center_layout)
        vertical_center.addStretch()
        
        main_layout.addLayout(vertical_center)
        self.setLayout(main_layout)

        # Ocean/underwater gradient background
        self.setStyleSheet("""
            StartScreen {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #0a4d68,
                                          stop: 0.3 #088395,
                                          stop: 0.6 #05bfdb,
                                          stop: 1 #00d9ff);
            }
            QScrollBar:vertical {
                background: transparent;
                width: 0px;
            }
        """)

    def start_game(self):
        self.main_window.start_game(self.control_mode)
    
    def go_back(self):
        """Return to control mode selection screen"""
        self.main_window.show_mode_selection()


class MazeGame(QGraphicsView):
    def __init__(self, main_window, control_mode='hand'):
        super().__init__()
        self.main_window = main_window
        self.control_mode = control_mode  # 'hand', 'eye', or 'head'

        # Scene setup - will be dynamically sized
        self.scene = QGraphicsScene()
        self.setScene(self.scene)
        
        # Base cell size (will be scaled based on window size)
        self.base_cell_size = 30
        self.cell_size = self.base_cell_size

        # Enhanced ball with 3D gradient effect
        self.ball_size_ratio = 0.73  # Ball is 73% of cell size
        self.ball = QGraphicsEllipseItem(0, 0, self.cell_size * self.ball_size_ratio, 
                                         self.cell_size * self.ball_size_ratio)
        self.update_ball_gradient()
        
        # Add shadow effect to ball
        ball_shadow = QGraphicsDropShadowEffect()
        ball_shadow.setBlurRadius(8)
        ball_shadow.setColor(QColor(0, 0, 0, 120))
        ball_shadow.setOffset(2, 3)
        self.ball.setGraphicsEffect(ball_shadow)
        
        self.scene.addItem(self.ball)
        self.ball.setPos(self.cell_size, self.cell_size)
        # Set ball's Z-value to ensure it's always visible on top
        self.ball.setZValue(10)  # Higher than walls and goal

        # Physics properties
        self.velocity = QPointF(0, 0)
        self.max_speed = 8
        self.friction = 0.92
        self.force_scale = 0.4

        # Define three levels: easy, medium, hard
        # 1 = wall, 0 = path, 2 = goal
        easy = [
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
            [1,0,0,0,1,0,0,0,0,0,1,0,0,1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1],
            [1,0,1,0,1,0,1,1,1,0,1,0,1,1,0,1,1,0,1,1,1,1,0,1,1,0,1,1,0,1],
            [1,0,1,0,1,0,0,0,1,0,1,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,0,1],
            [1,0,1,1,1,1,1,0,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,0,1,0,1],
            [1,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,1,0,0,1,0,1],
            [1,0,1,1,1,0,1,0,1,1,1,1,0,1,1,0,1,1,1,1,1,0,1,0,1,0,1,1,0,1],
            [1,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,1,0,1,0,1,0,0,0,0,1],
            [1,0,1,0,1,1,1,1,1,1,0,1,1,1,1,1,0,1,0,1,1,1,1,0,1,1,0,1,0,1],
            [1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,1,0,1,0,0,0,0,0,0,0,1,0,1],
            [1,1,1,1,1,1,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,1,0,1,0,1],
            [1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,1,0,1],
            [1,0,1,1,1,1,1,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,0,1],
            [1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,1,0,1],
            [1,1,1,1,0,1,1,1,1,1,1,0,1,1,0,1,1,1,1,1,0,1,0,1,1,1,0,1,0,1],
            [1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,1],
            [1,0,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,0,1],
            [1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1],
            [1,0,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1],
            [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,1],
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
        ]

        # medium: more winding corridors and extra detours
        medium = [
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
            [1,0,0,0,0,0,1,0,0,1,0,0,0,1,0,0,1,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,1,1],
            [1,0,1,1,1,0,1,0,1,1,1,1,0,1,0,1,1,1,1,1,0,1,0,1,1,1,1,1,0,1,1,1,0,1,1],
            [1,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1],
            [1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,0,1,1,1,1,0,1,1,1,0,1,1,0,1,1,0,1,1,1,1],
            [1,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1],
            [1,0,1,0,1,0,1,1,0,1,1,1,0,1,1,0,1,1,1,1,0,1,0,1,1,1,1,1,0,1,1,1,1,0,1],
            [1,0,1,0,0,0,0,1,0,0,0,1,0,1,0,0,0,1,0,0,0,1,0,1,0,0,0,0,0,0,0,1,0,0,1],
            [1,1,1,1,1,1,0,1,1,1,0,1,0,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1],
            [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1],
            [1,0,1,1,1,1,1,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1],
            [1,0,0,0,0,0,1,0,0,0,0,1,0,0,0,1,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,1,0,0,1],
            [1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,0,1,1,1,1,1,1],
            [1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1],
            [1,0,1,1,1,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,0,1],
            [1,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,1],
            [1,1,1,1,1,0,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1,1,1],
            [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,1],
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
        ]

        # hard: image-inspired winding maze with a long route to the goal
        hard = [
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
            [1,0,0,0,0,0,1,0,1,0,0,1,0,1,1,1,0,1,0,0,1,0,0,0,1,0,0,1,0,0,1,0,0,0,1],
            [1,1,1,1,0,1,1,0,1,1,1,1,0,1,0,1,1,1,1,0,1,1,1,0,1,1,0,1,0,1,1,1,1,0,1],
            [1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,1,0,1,0,0,0,0,1,0,0,0,1,0,1],
            [1,0,1,1,1,1,1,1,0,1,0,1,1,1,1,1,0,1,1,1,0,1,0,1,1,1,1,1,1,1,1,0,1,1,1],
            [1,0,1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,1],
            [1,0,1,0,1,1,0,1,1,1,1,0,1,1,0,1,1,1,0,1,1,0,1,1,1,1,0,1,1,1,0,1,1,0,1],
            [1,0,0,0,0,1,0,0,0,1,0,1,0,1,0,0,0,1,0,1,0,0,0,1,0,1,0,0,0,0,0,1,0,0,1],
            [1,1,1,1,0,1,1,1,0,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1],
            [1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1],
            [1,0,1,1,1,1,0,1,0,1,1,1,0,1,1,1,0,1,0,1,1,1,1,1,0,1,0,1,1,1,0,1,1,1,1],
            [1,0,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,1,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,1],
            [1,0,1,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,0,1,1,1,1,1,1,0,1],
            [1,0,1,0,0,0,0,1,0,0,0,0,0,1,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1],
            [1,1,1,0,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1],
            [1,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1],
            [1,0,1,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,0,1,1,1,1,1,1,0,1],
            [1,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,2,1],
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
        ]


        self.levels = [easy, medium, hard]
        self.current_level = 0  # 0=Level 1,1=Level 2,2=Level 3
        self.maze_layout = self.levels[self.current_level]

        # Store walls and goal
        self.walls = []
        self.goal = None
        
        # Draw initial maze
        self.draw_maze()
        self.update_scene_size()

        # Camera and MediaPipe setup
        self.cap = None
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize based on control mode
        if self.control_mode == 'hand':
            # Hand tracking setup
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Smoothing filters for hand tracking
            self.palm_x_filter = ExponentialMovingAverage(alpha=0.25)
            self.palm_y_filter = ExponentialMovingAverage(alpha=0.25)
            
            # Hand tracking state
            self.palm_position = None
            self.is_fist = False
            self.hand_detected = False
            
        elif self.control_mode == 'eye':
            # Eye tracking setup using MediaPipe FaceMesh
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Eye tracking variables
            self.left_sphere_locked = False
            self.left_sphere_local_offset = None
            self.left_calibration_nose_scale = None
            
            self.right_sphere_locked = False
            self.right_sphere_local_offset = None
            self.right_calibration_nose_scale = None
            
            # Nose indices for stable head tracking
            self.nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241, 
                                 461, 125, 354, 218, 438, 195, 167, 393, 165, 391,
                                 3, 248]
            
            self.R_ref_nose = [None]  # Reference rotation matrix
            
            # Gaze smoothing
            self.gaze_x_filter = ExponentialMovingAverage(alpha=0.2)
            self.gaze_y_filter = ExponentialMovingAverage(alpha=0.2)
            
            # Calibration
            self.calibration_offset_x = 0
            self.calibration_offset_y = 0
            
            # Eye tracking state
            self.gaze_position = None
            self.eyes_detected = False
        
        else:  # head tracking
            # Head tracking setup using MediaPipe FaceMesh
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,  # Don't need iris tracking for head movement
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Head rotation tracking (pitch and yaw angles)
            self.pitch_filter = ExponentialMovingAverage(alpha=0.25)  # Up/down rotation
            self.yaw_filter = ExponentialMovingAverage(alpha=0.25)    # Left/right rotation
            
            # Calibration for neutral head orientation
            self.calibrated_pitch = None
            self.calibrated_yaw = None
            
            # Head tracking state
            self.head_detected = False

        # Timer for game loop
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_game)

        # Game state
        self.paused = True if self.control_mode == 'hand' else False  # Eye tracking starts immediately when calibrated
        self.game_started = False
        self.game_completed = False  # Track if level is completed
        self.dead_zone = 0.1  # Center dead zone for more precise control

        # Statistics tracking
        self.start_time = None  # Time when game starts
        self.completion_time = None  # Time taken to reach goal
        self.wall_hit_count = 0  # Number of times ball hits walls
        self.wrong_path_count = 0  # Number of times ball moves backwards
        self.direction_change_count = 0  # Number of times user changes direction
        
        # For tracking wrong paths (ball position history)
        self.position_history = []  # List of visited positions
        self.last_ball_position = None  # Track last position for direction changes
        self.last_direction = None  # Track last movement direction
        self.was_colliding = False  # Track if ball was colliding in previous frame
        self.is_backtracking = False  # Track if currently backtracking

        # Stunning game view with enhanced borders
        self.setStyleSheet("""
            QGraphicsView {
                border: 5px solid qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                                stop: 0 #667eea, stop: 0.3 #764ba2,
                                                stop: 0.6 #f093fb, stop: 1 #4facfe);
                border-radius: 20px;
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #ffffff, stop: 0.5 #f8fafc, stop: 1 #e2e8f0);
            }
        """)
        
        # Enable smooth scaling
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
    
    def update_ball_gradient(self):
        """Update ball gradient based on current cell size"""
        ball_size = self.cell_size * self.ball_size_ratio
        ball_gradient = QRadialGradient(ball_size/2, ball_size/3, ball_size * 0.7)
        ball_gradient.setColorAt(0, QColor("#FF6B6B"))
        ball_gradient.setColorAt(0.3, QColor("#FF4757"))
        ball_gradient.setColorAt(0.7, QColor("#FF3742"))
        ball_gradient.setColorAt(1, QColor("#C44569"))
        self.ball.setBrush(QBrush(ball_gradient))
    
    def update_scene_size(self):
        """Update scene size based on current maze and cell size"""
        maze_height = len(self.maze_layout)
        maze_width = len(self.maze_layout[0]) if maze_height > 0 else 0
        scene_width = maze_width * self.cell_size
        scene_height = maze_height * self.cell_size
        self.scene.setSceneRect(0, 0, scene_width, scene_height)
        self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
    
    def resizeEvent(self, event):
        """Handle window resize to maintain proper scaling"""
        super().resizeEvent(event)
        if hasattr(self, 'maze_layout') and self.maze_layout:
            # Calculate optimal cell size based on available space
            maze_height = len(self.maze_layout)
            maze_width = len(self.maze_layout[0]) if maze_height > 0 else 0
            
            if maze_width > 0 and maze_height > 0:
                # Get available space (minus margins/borders)
                available_width = self.viewport().width() - 20
                available_height = self.viewport().height() - 20
                
                # Calculate cell size to fit
                cell_width = available_width / maze_width
                cell_height = available_height / maze_height
                
                # Use the smaller to maintain aspect ratio and fit both dimensions
                new_cell_size = min(cell_width, cell_height, self.base_cell_size * 2)  # Cap at 2x base size
                new_cell_size = max(new_cell_size, self.base_cell_size * 0.5)  # Min 50% of base size
                
                # Only redraw if size changed significantly
                if abs(new_cell_size - self.cell_size) > 2:
                    self.cell_size = new_cell_size
                    self.redraw_maze()
            
            # Fit view to scene
            self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
    
    def redraw_maze(self):
        """Redraw entire maze with new cell size"""
        # Store current ball position as grid coordinates
        if hasattr(self, 'ball') and self.ball:
            old_ball_x = self.ball.pos().x() / (self.cell_size if self.cell_size > 0 else 1)
            old_ball_y = self.ball.pos().y() / (self.cell_size if self.cell_size > 0 else 1)
        else:
            old_ball_x, old_ball_y = 1, 1
        
        # Update ball size and gradient
        ball_size = self.cell_size * self.ball_size_ratio
        self.ball.setRect(0, 0, ball_size, ball_size)
        self.update_ball_gradient()
        
        # Redraw maze
        self.draw_maze()
        self.update_scene_size()
        
        # Restore ball position in new grid
        self.ball.setPos(old_ball_x * self.cell_size, old_ball_y * self.cell_size)

    def draw_maze(self):
        # Clear existing walls/goal from scene so levels can be switched
        if hasattr(self, 'walls') and self.walls:
            for w in self.walls:
                try:
                    self.scene.removeItem(w)
                except Exception:
                    pass
        self.walls = []
        if hasattr(self, 'goal') and self.goal:
            try:
                self.scene.removeItem(self.goal)
            except Exception:
                pass
        self.goal = None

        for row, line in enumerate(self.maze_layout):
            for col, cell in enumerate(line):
                if cell == 1:
                    wall = QGraphicsRectItem(col * self.cell_size,
                                             row * self.cell_size,
                                             self.cell_size,
                                             self.cell_size)
                    # Enhanced wall gradient with 3D effect
                    wall_gradient = QLinearGradient(0, 0, self.cell_size, self.cell_size)
                    wall_gradient.setColorAt(0, QColor("#4A5568"))
                    wall_gradient.setColorAt(0.3, QColor("#2D3748"))
                    wall_gradient.setColorAt(0.7, QColor("#1A202C"))
                    wall_gradient.setColorAt(1, QColor("#171923"))
                    wall.setBrush(QBrush(wall_gradient))
                    self.scene.addItem(wall)
                    self.walls.append(wall)
                elif cell == 2:
                    self.goal = QGraphicsRectItem(col * self.cell_size,
                                                  row * self.cell_size,
                                                  self.cell_size,
                                                  self.cell_size)
                    # Enhanced goal with glowing effect
                    goal_gradient = QRadialGradient(self.cell_size/2, self.cell_size/2, self.cell_size/2)
                    goal_gradient.setColorAt(0, QColor("#48CC6C"))
                    goal_gradient.setColorAt(0.3, QColor("#2ECC71"))
                    goal_gradient.setColorAt(0.7, QColor("#27AE60"))
                    goal_gradient.setColorAt(1, QColor("#1E8449"))
                    self.goal.setBrush(QBrush(goal_gradient))
                    self.scene.addItem(self.goal)

    def set_level(self, index):
        """Switch to a given level index (0=easy,1=medium,2=hard) and redraw maze."""
        if index < 0 or index >= len(self.levels):
            return
        self.current_level = index
        self.maze_layout = self.levels[self.current_level]
        
        # Trigger resize to recalculate optimal cell size for new level
        self.redraw_maze()
        self.reset_game()

    def next_level(self):
        """Advance to next level (wraps)."""
        self.current_level = (self.current_level + 1) % len(self.levels)
        self.set_level(self.current_level)

    def detect_fist_and_palm(self, landmarks):
        """Detect if hand is making a fist and get palm position"""
        # Calculate palm center (average of wrist and middle finger base)
        wrist = landmarks.landmark[0]
        middle_base = landmarks.landmark[9]
        
        raw_x = (wrist.x + middle_base.x) / 2
        raw_y = (wrist.y + middle_base.y) / 2
        
        # Smooth the position
        smooth_x = self.palm_x_filter.update(raw_x)
        smooth_y = self.palm_y_filter.update(raw_y)
        
        palm_pos = (smooth_x, smooth_y)
        
        # Detect fist (all fingertips close to palm)
        fingertip_indices = [4, 8, 12, 16, 20]
        palm_center_y = landmarks.landmark[9].y
        
        closed_fingers = 0
        for tip_idx in fingertip_indices:
            tip = landmarks.landmark[tip_idx]
            # For thumb, check x distance; for others, check y distance
            if tip_idx == 4:
                if abs(tip.x - landmarks.landmark[2].x) < 0.05:
                    closed_fingers += 1
            else:
                if tip.y > palm_center_y:
                    closed_fingers += 1
        
        is_fist = closed_fingers >= 4
        
        return palm_pos, is_fist

    def apply_hand_control(self, palm_pos):
        """Convert hand position to ball force with dead zone"""
        if not palm_pos:
            return
            
        # Map hand position (0-1) to control input
        hand_x, hand_y = palm_pos
        
        # Apply dead zone around center
        center_x, center_y = 0.5, 0.5
        dx = hand_x - center_x
        dy = hand_y - center_y
        
        # Apply dead zone
        if abs(dx) < self.dead_zone:
            dx = 0
        else:
            dx = (dx - np.sign(dx) * self.dead_zone) / (0.5 - self.dead_zone)
        
        if abs(dy) < self.dead_zone:
            dy = 0
        else:
            dy = (dy - np.sign(dy) * self.dead_zone) / (0.5 - self.dead_zone)
        
        # Apply force to ball (Y coordinate matches hand movement naturally)
        force = QPointF(dx * self.force_scale, dy * self.force_scale)  # Positive dy: down hand = down ball
        self.apply_force(force)

    def apply_force(self, force):
        """Add force to velocity with speed limiting"""
        self.velocity += force
        
        # Limit maximum speed
        speed = np.sqrt(self.velocity.x()**2 + self.velocity.y()**2)
        if speed > self.max_speed:
            self.velocity *= self.max_speed / speed

    def update_physics(self):
        """Update ball position based on physics with collision prevention"""
        # Calculate next position
        current_pos = self.ball.pos()
        next_pos = current_pos + self.velocity
        
        # Check scene boundaries first
        scene_rect = self.scene.sceneRect()
        ball_size = self.cell_size * self.ball_size_ratio  # Dynamic ball size
        
        # Constrain to scene boundaries
        if next_pos.x() < scene_rect.left():
            next_pos.setX(scene_rect.left())
            self.velocity.setX(0)
        elif next_pos.x() + ball_size > scene_rect.right():
            next_pos.setX(scene_rect.right() - ball_size)
            self.velocity.setX(0)
            
        if next_pos.y() < scene_rect.top():
            next_pos.setY(scene_rect.top())
            self.velocity.setY(0)
        elif next_pos.y() + ball_size > scene_rect.bottom():
            next_pos.setY(scene_rect.bottom() - ball_size)
            self.velocity.setY(0)
        
        # Check wall collisions using bounding-box intersection to avoid overlaps,
        # and resolve penetration by moving out along the smallest axis.
        ball_rect_next = QRectF(next_pos.x(), next_pos.y(), ball_size, ball_size)
        collided = False

        for wall in self.walls:
            wall_rect = wall.sceneBoundingRect()
            if ball_rect_next.intersects(wall_rect):
                # Compute penetration depths on both axes
                # Positive values indicate how much the rects overlap
                overlap_left = ball_rect_next.right() - wall_rect.left()
                overlap_right = wall_rect.right() - ball_rect_next.left()
                overlap_top = ball_rect_next.bottom() - wall_rect.top()
                overlap_bottom = wall_rect.bottom() - ball_rect_next.top()

                # Only consider positive overlaps
                overlaps = [overlap_left, overlap_right, overlap_top, overlap_bottom]
                # Choose the smallest positive overlap to resolve
                min_overlap = min([o for o in overlaps if o > 0]) if any(o > 0 for o in overlaps) else None

                if min_overlap is not None:
                    # Resolve based on which side has the minimum penetration
                    if min_overlap == overlap_left:
                        # Push ball to the left of the wall
                        next_pos.setX(wall_rect.left() - ball_size)
                        # Reflect horizontal velocity
                        self.velocity.setX(-abs(self.velocity.x()) * 0.3)
                    elif min_overlap == overlap_right:
                        # Push ball to the right of the wall
                        next_pos.setX(wall_rect.right())
                        self.velocity.setX(abs(self.velocity.x()) * 0.3)
                    elif min_overlap == overlap_top:
                        # Push ball above the wall
                        next_pos.setY(wall_rect.top() - ball_size)
                        self.velocity.setY(-abs(self.velocity.y()) * 0.3)
                    elif min_overlap == overlap_bottom:
                        # Push ball below the wall
                        next_pos.setY(wall_rect.bottom())
                        self.velocity.setY(abs(self.velocity.y()) * 0.3)

                collided = True
                # After resolving one wall, recompute the candidate rect for remaining walls
                ball_rect_next = QRectF(next_pos.x(), next_pos.y(), ball_size, ball_size)

        # Apply the resolved position (or move freely if no collision)
        self.ball.setPos(next_pos)
        
        # Apply friction
        self.velocity *= self.friction
        
        # Stop very slow movement
        if abs(self.velocity.x()) < 0.1 and abs(self.velocity.y()) < 0.1:
            self.velocity = QPointF(0, 0)

    def check_collisions(self):
        """Handle wall collisions with improved detection"""
        current_pos = self.ball.pos()
        ball_size = self.cell_size * self.ball_size_ratio
        ball_radius = ball_size / 2  # Dynamic ball radius
        
        collision_occurred = False  # Track if any collision happens this frame
        
        # Check collision with each wall
        for wall in self.walls:
            wall_rect = wall.sceneBoundingRect()
            ball_center_x = current_pos.x() + ball_radius
            ball_center_y = current_pos.y() + ball_radius
            
            # Check if ball center is inside wall bounds plus ball radius
            if (wall_rect.left() - ball_radius <= ball_center_x <= wall_rect.right() + ball_radius and
                wall_rect.top() - ball_radius <= ball_center_y <= wall_rect.bottom() + ball_radius):
                
                # Calculate distances to each wall edge
                dist_left = ball_center_x - wall_rect.left()
                dist_right = wall_rect.right() - ball_center_x
                dist_top = ball_center_y - wall_rect.top()
                dist_bottom = wall_rect.bottom() - ball_center_y
                
                # Find the closest edge
                min_dist = min(dist_left, dist_right, dist_top, dist_bottom)
                
                # Resolve collision by moving ball outside the wall
                collision_occurred = True
                if min_dist == dist_left and dist_left < ball_radius:
                    # Hit left edge - push ball to the left
                    self.ball.setX(wall_rect.left() - 2 * ball_radius)
                    self.velocity.setX(-abs(self.velocity.x()) * 0.3)  # Bounce left
                elif min_dist == dist_right and dist_right < ball_radius:
                    # Hit right edge - push ball to the right
                    self.ball.setX(wall_rect.right())
                    self.velocity.setX(abs(self.velocity.x()) * 0.3)  # Bounce right
                elif min_dist == dist_top and dist_top < ball_radius:
                    # Hit top edge - push ball up
                    self.ball.setY(wall_rect.top() - 2 * ball_radius)
                    self.velocity.setY(-abs(self.velocity.y()) * 0.3)  # Bounce up
                elif min_dist == dist_bottom and dist_bottom < ball_radius:
                    # Hit bottom edge - push ball down
                    self.ball.setY(wall_rect.bottom())
                    self.velocity.setY(abs(self.velocity.y()) * 0.3)  # Bounce down
                
                break  # Only handle one collision per frame
        
        # Count wall hit only on initial impact (not continuous contact)
        if collision_occurred and not self.was_colliding:
            self.wall_hit_count += 1
        
        # Update collision state for next frame
        self.was_colliding = collision_occurred

    def constrain_ball(self):
        """Keep ball within scene bounds with proper collision"""
        scene_rect = self.scene.sceneRect()
        current_pos = self.ball.pos()
        ball_size = self.cell_size * self.ball_size_ratio  # Dynamic ball size
        
        # Check left boundary
        if current_pos.x() < scene_rect.left():
            self.ball.setX(scene_rect.left())
            if self.velocity.x() < 0:
                self.velocity.setX(-self.velocity.x() * 0.3)  # Bounce with energy loss
                
        # Check right boundary
        elif current_pos.x() + ball_size > scene_rect.right():
            self.ball.setX(scene_rect.right() - ball_size)
            if self.velocity.x() > 0:
                self.velocity.setX(-self.velocity.x() * 0.3)  # Bounce with energy loss
                
        # Check top boundary
        if current_pos.y() < scene_rect.top():
            self.ball.setY(scene_rect.top())
            if self.velocity.y() < 0:
                self.velocity.setY(-self.velocity.y() * 0.3)  # Bounce with energy loss
                
        # Check bottom boundary
        elif current_pos.y() + ball_size > scene_rect.bottom():
            self.ball.setY(scene_rect.bottom() - ball_size)
            if self.velocity.y() > 0:
                self.velocity.setY(-self.velocity.y() * 0.3)  # Bounce with energy loss

    def compute_scale(self, points_3d):
        """Compute average pairwise distance for scale estimation"""
        n = len(points_3d)
        total = 0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(points_3d[i] - points_3d[j])
                total += dist
                count += 1
        return total / count if count > 0 else 1.0

    def compute_head_pose(self, face_landmarks, indices, frame_width, frame_height):
        """Compute head center and rotation from nose landmarks"""
        # Extract 3D positions
        points_3d = np.array([
            [face_landmarks[i].x * frame_width, 
             face_landmarks[i].y * frame_height, 
             face_landmarks[i].z * frame_width]
            for i in indices
        ])
        
        # Compute center
        center = np.mean(points_3d, axis=0)
        
        # PCA for orientation
        centered = points_3d - center
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvecs = eigvecs[:, np.argsort(-eigvals)]
        
        # Ensure right-handed coordinate system
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 2] *= -1
        
        r = Rscipy.from_matrix(eigvecs)
        roll, pitch, yaw = r.as_euler('zyx', degrees=False)
        R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()
        
        # Stabilize with reference matrix
        if self.R_ref_nose[0] is None:
            self.R_ref_nose[0] = R_final.copy()
        else:
            R_ref = self.R_ref_nose[0]
            for i in range(3):
                if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                    R_final[:, i] *= -1
        
        return center, R_final, points_3d

    def apply_eye_control(self, gaze_x, gaze_y):
        """Convert gaze position to ball force"""
        if gaze_x is None or gaze_y is None:
            return
        
        # Use calibration offsets (center gaze position)
        dx = gaze_x - self.calibration_offset_x
        dy = gaze_y - self.calibration_offset_y
        
        # Apply dead zone (smaller for eye tracking)
        dead_zone = 0.05
        if abs(dx) < dead_zone:
            dx = 0
        else:
            dx = (dx - np.sign(dx) * dead_zone)
        
        if abs(dy) < dead_zone:
            dy = 0
        else:
            dy = (dy - np.sign(dy) * dead_zone)
        
        # Apply force directly (reduced speed for eye tracking: 0.5 -> 0.25)
        force = QPointF(dx * self.force_scale * 0.25, dy * self.force_scale * 0.25)
        self.apply_force(force)
    
    def calculate_head_rotation(self, face_landmarks, img_w, img_h):
        """Calculate head pitch (up/down) and yaw (left/right) angles"""
        # Get key facial landmarks for head pose estimation
        nose_tip = face_landmarks[1]
        chin = face_landmarks[152]
        left_eye = face_landmarks[33]
        right_eye = face_landmarks[263]
        left_mouth = face_landmarks[61]
        right_mouth = face_landmarks[291]
        
        # Convert normalized coordinates to pixel coordinates
        face_3d = []
        face_2d = []
        
        for idx, lm in enumerate([nose_tip, chin, left_eye, right_eye, left_mouth, right_mouth]):
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])
        
        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)
        
        # Camera matrix (simple approximation)
        focal_length = 1 * img_w
        cam_matrix = np.array([[focal_length, 0, img_h / 2],
                               [0, focal_length, img_w / 2],
                               [0, 0, 1]])
        
        dist_matrix = np.zeros((4, 1), dtype=np.float64)
        
        # Solve PnP to get rotation vector
        success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
        
        # Convert rotation vector to rotation matrix
        rmat, jac = cv2.Rodrigues(rot_vec)
        
        # Get angles from rotation matrix
        angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)
        
        # Get rotation angles in degrees
        pitch = angles[0] * 360  # Up/down rotation
        yaw = angles[1] * 360    # Left/right rotation
        
        return pitch, yaw
    
    def apply_head_control(self, pitch, yaw):
        """Convert head rotation angles to ball force with dead zone and calibration"""
        if pitch is None or yaw is None:
            return
        
        # Use calibrated neutral orientation if available
        if self.calibrated_pitch is not None:
            pitch_offset = pitch - self.calibrated_pitch
            yaw_offset = yaw - self.calibrated_yaw
        else:
            pitch_offset = pitch
            yaw_offset = yaw
        
        # Apply dead zone (ignore small rotations)
        if abs(pitch_offset) < 5:  # 5 degrees dead zone
            pitch_offset = 0
        if abs(yaw_offset) < 5:
            yaw_offset = 0
        
        # Normalize and scale the offsets
        # Typical head rotation is about ±30 degrees, so normalize to -1 to 1
        dx = np.clip(yaw_offset / 30, -1, 1)    # Yaw controls horizontal (left/right)
        dy = np.clip(-pitch_offset / 30, -1, 1)  # Pitch controls vertical (inverted: look up = ball up)
        
        # Apply force to ball (turn head right = ball moves right, look up = ball moves up)
        force = QPointF(dx * self.force_scale, dy * self.force_scale)
        self.apply_force(force)

    def start_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.timer.start(16)  # ~60 FPS
        self.game_started = True
        # Start timer for statistics when game actually starts (not paused)
        if self.start_time is None and not self.paused:
            import time
            self.start_time = time.time()

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()
            self.cap = None
        self.timer.stop()
        self.game_started = False

    def update_game(self):
        if not self.game_started or self.cap is None:
            return
            
        ret, frame = self.cap.read()
        if not ret:
            return

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if self.control_mode == 'hand':
            # Hand tracking mode
            results = self.hands.process(rgb_frame)
            self.hand_detected = False
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.hand_detected = True
                    
                    # Get palm position and detect fist
                    palm_pos, is_fist = self.detect_fist_and_palm(hand_landmarks)
                    self.palm_position = palm_pos
                    self.is_fist = is_fist
                    
                    # Pause/unpause with fist
                    if is_fist:
                        self.paused = True
                    else:
                        if self.paused and palm_pos:
                            self.paused = False
                            # Start timer when unpaused for the first time
                            if self.start_time is None:
                                import time
                                self.start_time = time.time()
                    
                    # Apply hand control if not paused
                    if not self.paused:
                        self.apply_hand_control(palm_pos)
                    
                    # Draw hand landmarks
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Draw palm tracking circle
                    if palm_pos:
                        cx, cy = int(palm_pos[0] * w), int(palm_pos[1] * h)
                        color = (0, 0, 255) if is_fist else (0, 255, 0)
                        cv2.circle(frame, (cx, cy), 15, color, -1)
                        cv2.circle(frame, (cx, cy), 20, (255, 255, 255), 2)
                    
                    break
            
            # Update physics
            if not self.paused and not self.game_completed:
                self.update_physics()
                self.check_collisions()
                self.constrain_ball()
                self.track_movement_stats()  # Track movement statistics
                
                # Check goal - ball must be fully on the goal
                if self.goal and not self.game_completed:
                    ball_rect = self.ball.sceneBoundingRect()
                    goal_rect = self.goal.sceneBoundingRect()
                    ball_center_x = ball_rect.center().x()
                    ball_center_y = ball_rect.center().y()
                    
                    # Check if ball center is within goal bounds (with small margin)
                    margin = ball_rect.width() * 0.3  # Ball must be 70% inside goal
                    if (goal_rect.left() + margin <= ball_center_x <= goal_rect.right() - margin and
                        goal_rect.top() + margin <= ball_center_y <= goal_rect.bottom() - margin):
                        # Record completion time
                        import time
                        if self.start_time is not None:
                            self.completion_time = time.time() - self.start_time
                        
                        print("🎉 Goal Reached!")
                        # Print statistics
                        stats = self.get_stats_summary()
                        print(f"📊 Statistics:")
                        print(f"   ⏱️  Time: {stats['time']}")
                        print(f"   💥 Wall Hits: {stats['wall_hits']}")
                        print(f"   🔄 Wrong Paths: {stats['wrong_paths']}")
                        print(f"   🎯 Direction Changes: {stats['direction_changes']}")
                        
                        # Save statistics to CSV immediately
                        self.save_stats_to_csv()
                        
                        self.game_completed = True
                        self.paused = True
                        self.velocity = QPointF(0, 0)  # Stop ball completely
                        self.ball.setZValue(100)
                        self.main_window.show_win_message()
                        self.show_level_complete_popup()

            # Text overlay
            status = "FIST - PAUSED" if self.is_fist else ("MOVING" if not self.paused else "READY")
            cv2.putText(frame, f"Status: {status}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Move hand UP/DOWN/LEFT/RIGHT to control ball", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, "Make fist to pause | ESC to exit", (10, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Hand Tracking", frame)
            
        elif self.control_mode == 'eye':
            results = self.face_mesh.process(rgb_frame)
            self.eyes_detected = False
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark
                self.eyes_detected = True
                
                # Index for iris centers
                left_iris_idx = 468
                right_iris_idx = 473
                left_iris = face_landmarks[left_iris_idx]
                right_iris = face_landmarks[right_iris_idx]
                
                # Compute head pose
                try:
                    head_center, R_final, nose_points_3d = self.compute_head_pose(
                        face_landmarks, self.nose_indices, w, h
                    )
                    
                    base_radius = 20
                    
                    # Left eye tracking
                    x_iris_l = int(left_iris.x * w)
                    y_iris_l = int(left_iris.y * h)
                    
                    if not self.left_sphere_locked:
                        cv2.circle(frame, (x_iris_l, y_iris_l), 10, (255, 25, 25), 2)
                    else:
                        current_nose_scale = self.compute_scale(nose_points_3d)
                        scale_ratio = current_nose_scale / self.left_calibration_nose_scale if self.left_calibration_nose_scale else 1.0
                        scaled_offset = self.left_sphere_local_offset * scale_ratio
                        sphere_world_l = head_center + R_final @ scaled_offset
                        x_sphere_l, y_sphere_l = int(sphere_world_l[0]), int(sphere_world_l[1])
                        scaled_radius_l = int(base_radius * scale_ratio)
                        cv2.circle(frame, (x_sphere_l, y_sphere_l), scaled_radius_l, (255, 255, 25), 2)
                    
                    # Right eye tracking
                    x_iris_r = int(right_iris.x * w)
                    y_iris_r = int(right_iris.y * h)
                    
                    if not self.right_sphere_locked:
                        cv2.circle(frame, (x_iris_r, y_iris_r), 10, (25, 255, 25), 2)
                    else:
                        current_nose_scale = self.compute_scale(nose_points_3d)
                        scale_ratio_r = current_nose_scale / self.right_calibration_nose_scale if self.right_calibration_nose_scale else 1.0
                        scaled_offset_r = self.right_sphere_local_offset * scale_ratio_r
                        sphere_world_r = head_center + R_final @ scaled_offset_r
                        x_sphere_r, y_sphere_r = int(sphere_world_r[0]), int(sphere_world_r[1])
                        scaled_radius_r = int(base_radius * scale_ratio_r)
                        cv2.circle(frame, (x_sphere_r, y_sphere_r), scaled_radius_r, (25, 255, 255), 2)
                    
                    # If both eyes are calibrated, compute gaze and control ball
                    if self.left_sphere_locked and self.right_sphere_locked:
                        iris_3d_left = np.array([left_iris.x * w, left_iris.y * h, left_iris.z * w])
                        iris_3d_right = np.array([right_iris.x * w, right_iris.y * h, right_iris.z * w])
                        
                        # Draw gaze rays
                        cv2.line(frame, (x_sphere_l, y_sphere_l), (x_iris_l, y_iris_l), (55, 255, 0), 2)
                        cv2.line(frame, (x_sphere_r, y_sphere_r), (x_iris_r, y_iris_r), (55, 255, 0), 2)
                        
                        # Calculate gaze directions
                        left_gaze_dir = iris_3d_left - sphere_world_l
                        left_gaze_dir /= np.linalg.norm(left_gaze_dir)
                        
                        right_gaze_dir = iris_3d_right - sphere_world_r
                        right_gaze_dir /= np.linalg.norm(right_gaze_dir)
                        
                        # Combined gaze
                        combined_gaze = (left_gaze_dir + right_gaze_dir) / 2
                        combined_gaze /= np.linalg.norm(combined_gaze)
                        
                        # Convert to control signals
                        gaze_x = self.gaze_x_filter.update(combined_gaze[0] * 5.0)
                        gaze_y = self.gaze_y_filter.update(combined_gaze[1] * 5.0)
                        
                        self.gaze_position = (gaze_x, gaze_y)
                        
                        # Apply eye control
                        self.apply_eye_control(gaze_x, gaze_y)
                        
                        # Draw combined gaze ray
                        combined_origin = (sphere_world_l + sphere_world_r) / 2
                        gaze_end_x = int(combined_origin[0] + combined_gaze[0] * 150)
                        gaze_end_y = int(combined_origin[1] + combined_gaze[1] * 150)
                        cv2.line(frame, (int(combined_origin[0]), int(combined_origin[1])), 
                                (gaze_end_x, gaze_end_y), (255, 255, 10), 3)
                        
                        # Display gaze values
                        cv2.putText(frame, f"Gaze: ({gaze_x:.3f}, {gaze_y:.3f})", (10, 110),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        if self.calibration_offset_x != 0 or self.calibration_offset_y != 0:
                            offset_x = gaze_x - self.calibration_offset_x
                            offset_y = gaze_y - self.calibration_offset_y
                            cv2.putText(frame, f"Offset: ({offset_x:.3f}, {offset_y:.3f})", (10, 135),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                except Exception as e:
                    cv2.putText(frame, f"Eye tracking error: {str(e)[:30]}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Update physics when eyes are locked
            if self.left_sphere_locked and self.right_sphere_locked and not self.game_completed:
                # Start timer when eyes are locked for the first time
                if self.start_time is None:
                    import time
                    self.start_time = time.time()
                
                self.update_physics()
                self.check_collisions()
                self.constrain_ball()
                self.track_movement_stats()  # Track movement statistics
                
                # Check goal - ball must be fully on the goal
                if self.goal and not self.game_completed:
                    ball_rect = self.ball.sceneBoundingRect()
                    goal_rect = self.goal.sceneBoundingRect()
                    ball_center_x = ball_rect.center().x()
                    ball_center_y = ball_rect.center().y()
                    
                    # Check if ball center is within goal bounds (with small margin)
                    margin = ball_rect.width() * 0.3  # Ball must be 70% inside goal
                    if (goal_rect.left() + margin <= ball_center_x <= goal_rect.right() - margin and
                        goal_rect.top() + margin <= ball_center_y <= goal_rect.bottom() - margin):
                        # Record completion time
                        import time
                        if self.start_time is not None:
                            self.completion_time = time.time() - self.start_time
                        
                        print("🎉 Goal Reached!")
                        # Print statistics
                        stats = self.get_stats_summary()
                        print(f"📊 Statistics:")
                        print(f"   ⏱️  Time: {stats['time']}")
                        print(f"   💥 Wall Hits: {stats['wall_hits']}")
                        print(f"   🔄 Wrong Paths: {stats['wrong_paths']}")
                        print(f"   🎯 Direction Changes: {stats['direction_changes']}")
                        
                        # Save statistics to CSV immediately
                        self.save_stats_to_csv()
                        
                        self.game_completed = True
                        self.velocity = QPointF(0, 0)  # Stop ball completely
                        self.ball.setZValue(100)
                        self.main_window.show_win_message()
                        self.show_level_complete_popup()

            # Instructions overlay
            if not self.left_sphere_locked:
                cv2.putText(frame, "Step 1: Press L to lock LEFT eye sphere", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            elif not self.right_sphere_locked:
                cv2.putText(frame, "Step 2: Press R to lock RIGHT eye sphere", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                cv2.putText(frame, "PLAYING! Look around to move ball", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, "Press S to calibrate center position", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.putText(frame, "ESC to exit", (10, h - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Eye Tracking", frame)
            
            # Handle key presses for eye tracking calibration
            key = cv2.waitKey(1) & 0xFF
            if key == ord('l') and not self.left_sphere_locked:  # Lock left eye
                if self.eyes_detected:
                    try:
                        face_landmarks = results.multi_face_landmarks[0].landmark
                        head_center, R_final, nose_points_3d = self.compute_head_pose(
                            face_landmarks, self.nose_indices, w, h
                        )
                        left_iris = face_landmarks[468]
                        iris_3d_left = np.array([left_iris.x * w, left_iris.y * h, left_iris.z * w])
                        offset_world = iris_3d_left - head_center
                        self.left_sphere_local_offset = np.linalg.inv(R_final) @ offset_world
                        self.left_calibration_nose_scale = self.compute_scale(nose_points_3d)
                        self.left_sphere_locked = True
                        print("✓ Left eye locked!")
                    except:
                        print("× Failed to lock left eye")
            elif key == ord('r') and not self.right_sphere_locked:  # Lock right eye
                if self.eyes_detected:
                    try:
                        face_landmarks = results.multi_face_landmarks[0].landmark
                        head_center, R_final, nose_points_3d = self.compute_head_pose(
                            face_landmarks, self.nose_indices, w, h
                        )
                        right_iris = face_landmarks[473]
                        iris_3d_right = np.array([right_iris.x * w, right_iris.y * h, right_iris.z * w])
                        offset_world = iris_3d_right - head_center
                        self.right_sphere_local_offset = np.linalg.inv(R_final) @ offset_world
                        self.right_calibration_nose_scale = self.compute_scale(nose_points_3d)
                        self.right_sphere_locked = True
                        print("✓ Right eye locked!")
                    except:
                        print("× Failed to lock right eye")
            elif key == ord('s') and self.left_sphere_locked and self.right_sphere_locked:  # Calibrate center
                if self.gaze_position:
                    self.calibration_offset_x = self.gaze_position[0]
                    self.calibration_offset_y = self.gaze_position[1]
                    print(f"✓ Center calibrated at ({self.calibration_offset_x:.3f}, {self.calibration_offset_y:.3f})")
            elif key == 27:  # ESC
                self.stop_camera()
                return
        
        else:  # Head tracking mode
            results = self.face_mesh.process(rgb_frame)
            self.head_detected = False
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark
                self.head_detected = True
                
                # Calculate head rotation angles
                pitch, yaw = self.calculate_head_rotation(face_landmarks, w, h)
                
                # Smooth the rotation angles
                smooth_pitch = self.pitch_filter.update(pitch)
                smooth_yaw = self.yaw_filter.update(yaw)
                
                # Apply head control based on rotation
                if not self.game_completed:
                    self.apply_head_control(smooth_pitch, smooth_yaw)
                
                # Draw nose tip for visual feedback
                nose_tip = face_landmarks[1]
                cx, cy = int(nose_tip.x * w), int(nose_tip.y * h)
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)
                cv2.circle(frame, (cx, cy), 15, (255, 255, 255), 2)
                
                # Display head rotation angles
                cv2.putText(frame, f"Pitch: {smooth_pitch:.1f}° (Up/Down)", (10, h - 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Yaw: {smooth_yaw:.1f}° (Left/Right)", (10, h - 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Update physics when head is detected
            if self.head_detected and not self.game_completed:
                # Start timer when head is detected for the first time
                if self.start_time is None:
                    import time
                    self.start_time = time.time()
                
                self.update_physics()
                self.check_collisions()
                self.constrain_ball()
                self.track_movement_stats()  # Track movement statistics
                
                # Check goal - ball must be fully on the goal
                if self.goal and not self.game_completed:
                    ball_rect = self.ball.sceneBoundingRect()
                    goal_rect = self.goal.sceneBoundingRect()
                    ball_center_x = ball_rect.center().x()
                    ball_center_y = ball_rect.center().y()
                    
                    # Check if ball center is within goal bounds (with small margin)
                    margin = ball_rect.width() * 0.3  # Ball must be 70% inside goal
                    if (goal_rect.left() + margin <= ball_center_x <= goal_rect.right() - margin and
                        goal_rect.top() + margin <= ball_center_y <= goal_rect.bottom() - margin):
                        # Record completion time
                        import time
                        if self.start_time is not None:
                            self.completion_time = time.time() - self.start_time
                        
                        print("🎉 Goal Reached!")
                        # Print statistics
                        stats = self.get_stats_summary()
                        print(f"📊 Statistics:")
                        print(f"   ⏱️  Time: {stats['time']}")
                        print(f"   💥 Wall Hits: {stats['wall_hits']}")
                        print(f"   🔄 Wrong Paths: {stats['wrong_paths']}")
                        print(f"   🎯 Direction Changes: {stats['direction_changes']}")
                        
                        # Save statistics to CSV immediately
                        self.save_stats_to_csv()
                        
                        self.game_completed = True
                        self.velocity = QPointF(0, 0)  # Stop ball completely
                        self.ball.setZValue(100)
                        self.main_window.show_win_message()
                        self.show_level_complete_popup()
            
            # Instructions overlay
            cv2.putText(frame, "PLAYING! Turn your head to control the ball", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if self.calibrated_pitch is None:
                cv2.putText(frame, "Press C to calibrate neutral position (optional)", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            else:
                cv2.putText(frame, "Neutral position calibrated! Turn head to play", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            cv2.putText(frame, "Press ESC to exit", (10, h - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Head Tracking", frame)
            
            # Handle key presses for head tracking
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):  # Calibrate neutral orientation
                if self.head_detected and hasattr(self, 'pitch_filter') and self.pitch_filter.value is not None:
                    self.calibrated_pitch = self.pitch_filter.value
                    self.calibrated_yaw = self.yaw_filter.value
                    print(f"[Neutral orientation calibrated at: Pitch={self.calibrated_pitch:.1f}°, Yaw={self.calibrated_yaw:.1f}°]")
            elif key == 27:  # ESC
                self.stop_camera()
                return

        # Common key handling
        if cv2.waitKey(1) & 0xFF == 27:
            self.stop_camera()

    def show_level_complete_popup(self):
        """Show popup message when level is completed"""
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle("🎉 Level Complete!")
        
        level_names = ["Level 1", "Level 2", "Level 3"]
        current_level_name = level_names[self.current_level] if self.current_level < len(level_names) else f"Level {self.current_level + 1}"
        
        msg.setText(f"🎊 Congratulations! 🎊\n\nYou finished {current_level_name}!")
        msg.setInformativeText("What would you like to do next?")
        
        # Add custom buttons
        stats_btn = msg.addButton("📊 View Stats", QMessageBox.HelpRole)
        next_btn = None
        if self.current_level < len(self.levels) - 1:
            next_btn = msg.addButton("Next Level ➡️", QMessageBox.AcceptRole)
        restart_btn = msg.addButton("Restart 🔄", QMessageBox.ActionRole)
        menu_btn = msg.addButton("Main Menu 🏠", QMessageBox.RejectRole)
        
        # Style the message box
        msg.setStyleSheet("""
            QMessageBox {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #f8fafc, stop: 1 #e2e8f0);
            }
            QMessageBox QLabel {
                color: #1e293b;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #4fc3f7, stop: 1 #0288d1);
                color: white;
                border: 2px solid rgba(255, 255, 255, 0.3);
                border-radius: 8px;
                padding: 8px 20px;
                font-weight: bold;
                font-size: 12px;
                min-width: 100px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #6dd5fa, stop: 1 #29b6f6);
            }
        """)
        
        msg.exec_()
        
        # Handle button clicks
        clicked_button = msg.clickedButton()
        if clicked_button == stats_btn:
            # Show statistics in a new dialog
            self.show_stats_dialog()
            # Show the completion popup again after viewing stats
            self.show_level_complete_popup()
            return
        elif next_btn is not None and clicked_button == next_btn:
            # Go to next level
            next_level_index = self.current_level + 1
            # Update the game's level
            self.set_level(next_level_index)
            # Update the GameScreen's level buttons visibility
            if hasattr(self.main_window, 'game_screen') and self.main_window.game_screen:
                self.main_window.game_screen.update_level_buttons_visibility()
        elif clicked_button == restart_btn:
            # Restart current level
            self.reset_game()
        elif clicked_button == menu_btn:
            # Go back to main menu
            self.main_window.show_start_screen()
    
    def show_stats_dialog(self):
        """Show statistics in a dialog box"""
        stats = self.get_stats_summary()
        level_names = ["Level 1", "Level 2", "Level 3"]
        current_level_name = level_names[self.current_level] if self.current_level < len(level_names) else f"Level {self.current_level + 1}"
        control_mode_name = self.control_mode.capitalize() + " Tracking"
        
        stats_dialog = QMessageBox()
        stats_dialog.setIcon(QMessageBox.Information)
        stats_dialog.setWindowTitle("📊 Game Statistics")
        
        stats_text = f"""<div style='font-size: 13px; line-height: 1.8;'>
<p><b>Level:</b> {current_level_name}</p>
<p><b>Control Mode:</b> {control_mode_name}</p>
<hr>
<p><b>⏱️ Time:</b> {stats['time']}</p>
<p><b>💥 Wall Hits:</b> {stats['wall_hits']}</p>
<p><b>🔄 Wrong Paths:</b> {stats['wrong_paths']}</p>
<p><b>🎯 Direction Changes:</b> {stats['direction_changes']}</p>
</div>"""
        
        stats_dialog.setText(stats_text)
        
        # Add OK button and center it
        ok_btn = stats_dialog.addButton(QMessageBox.Ok)
        
        stats_dialog.setStyleSheet("""
            QMessageBox {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #f8fafc, stop: 1 #e2e8f0);
            }
            QMessageBox QLabel {
                color: #1e293b;
                font-size: 13px;
            }
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #4fc3f7, stop: 1 #0288d1);
                color: white;
                border: 2px solid rgba(255, 255, 255, 0.3);
                border-radius: 8px;
                padding: 8px 20px;
                font-weight: bold;
                font-size: 12px;
                min-width: 100px;
                margin: 0 auto;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                          stop: 0 #6dd5fa, stop: 1 #29b6f6);
            }
        """)
        
        stats_dialog.exec_()

    def reset_game(self):
        self.ball.setPos(self.cell_size, self.cell_size)  # Start at (1,1) in grid
        self.velocity = QPointF(0, 0)
        self.game_completed = False  # Reset completion flag
        self.paused = True
        # Ensure ball is visible on top when game resets
        self.ball.setZValue(10)
        # Reset smoothing filters if in hand tracking mode
        if self.control_mode == 'hand':
            self.palm_x_filter = ExponentialMovingAverage(alpha=0.25)
            self.palm_y_filter = ExponentialMovingAverage(alpha=0.25)
        
        # Reset statistics
        import time
        self.start_time = None
        self.completion_time = None
        self.wall_hit_count = 0
        self.wrong_path_count = 0
        self.direction_change_count = 0
        self.position_history = []
        self.last_ball_position = None
        self.last_direction = None
        self.was_colliding = False
        self.is_backtracking = False

    def get_speed(self):
        """Get current ball speed"""
        return np.sqrt(self.velocity.x()**2 + self.velocity.y()**2)
    
    def track_movement_stats(self):
        """Track wrong paths and direction changes based on ball movement"""
        current_pos = self.ball.pos()
        ball_size = self.cell_size * self.ball_size_ratio
        
        # Get current grid position (rounded to nearest cell)
        current_grid_x = round(current_pos.x() / self.cell_size)
        current_grid_y = round(current_pos.y() / self.cell_size)
        current_grid_pos = (current_grid_x, current_grid_y)
        
        # Skip if position hasn't changed significantly
        if self.position_history and current_grid_pos == self.position_history[-1]:
            # Same cell, don't process
            pass
        else:
            # Position changed - check if this is backtracking
            found_backtrack = False
            
            if len(self.position_history) >= 3:  # Need at least 3 positions to detect backtracking
                # Check if current position matches any earlier position (not the immediate previous ones)
                # Look back in history, skipping the last 2 positions
                for i in range(len(self.position_history) - 2):
                    if current_grid_pos == self.position_history[i]:
                        # Found backtracking!
                        if not self.is_backtracking:
                            self.wrong_path_count += 1
                            self.is_backtracking = True
                        # Remove the wrong path from history (positions after the backtrack point)
                        # Don't add the current position again since it's already at position i
                        self.position_history = self.position_history[:i+1]
                        found_backtrack = True
                        break
            
            # If not backtracking, add this as a new position
            if not found_backtrack:
                self.position_history.append(current_grid_pos)
                # Reset backtracking flag only when moving to completely new territory
                # (not in the existing history at all)
                if current_grid_pos not in self.position_history[:-1]:
                    self.is_backtracking = False
        
        # Track direction changes for gesture-based control
        if self.last_ball_position is not None:
            # Calculate movement direction
            dx = current_pos.x() - self.last_ball_position.x()
            dy = current_pos.y() - self.last_ball_position.y()
            
            # Only track if there's significant movement
            if abs(dx) > 1 or abs(dy) > 1:
                # Determine primary direction (horizontal or vertical)
                if abs(dx) > abs(dy):
                    current_direction = 'right' if dx > 0 else 'left'
                else:
                    current_direction = 'down' if dy > 0 else 'up'
                
                # Check if direction changed
                if self.last_direction is not None and self.last_direction != current_direction:
                    self.direction_change_count += 1
                
                self.last_direction = current_direction
        
        # Update last position
        self.last_ball_position = QPointF(current_pos.x(), current_pos.y())
    
    def get_stats_summary(self):
        """Get formatted statistics summary"""
        if self.completion_time is not None:
            time_str = f"{self.completion_time:.2f}s"
        else:
            import time
            if self.start_time is not None:
                elapsed = time.time() - self.start_time
                time_str = f"{elapsed:.2f}s"
            else:
                time_str = "0.00s"
        
        stats = {
            'time': time_str,
            'wall_hits': self.wall_hit_count,
            'wrong_paths': self.wrong_path_count,
            'direction_changes': self.direction_change_count
        }
        return stats
    
    def save_stats_to_csv(self):
        """Save statistics to CSV file"""
        csv_filename = 'game_statistics.csv'
        file_exists = os.path.isfile(csv_filename)
        
        # Get current statistics
        stats = self.get_stats_summary()
        
        # Prepare data row
        level_names = ["Level 1", "Level 2", "Level 3"]
        current_level_name = level_names[self.current_level] if self.current_level < len(level_names) else f"Level {self.current_level + 1}"
        
        # Get control mode name
        control_mode_name = self.control_mode.capitalize() + " Tracking"
        
        # Write to CSV
        try:
            with open(csv_filename, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['Control Mode', 'Level', 'Time (s)', 'Wall Hits', 'Wrong Paths', 'Direction Changes']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                # Write header if file is new
                if not file_exists:
                    writer.writeheader()
                
                # Write data row
                writer.writerow({
                    'Control Mode': control_mode_name,
                    'Level': current_level_name,
                    'Time (s)': stats['time'].replace('s', ''),
                    'Wall Hits': stats['wall_hits'],
                    'Wrong Paths': stats['wrong_paths'],
                    'Direction Changes': stats['direction_changes']
                })
            
            print(f"✅ Statistics saved to {csv_filename}")
        except Exception as e:
            print(f"❌ Error saving statistics: {e}")


class GameScreen(QWidget):
    def __init__(self, main_window, control_mode='hand'):
        super().__init__()
        self.main_window = main_window
        self.control_mode = control_mode
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)

        # Maze game - set size policy to expand
        self.game = MazeGame(self.main_window, self.control_mode)
        self.game.setSizePolicy(self.game.sizePolicy().Policy.Expanding, 
                                self.game.sizePolicy().Policy.Expanding)
        layout.addWidget(self.game, stretch=1)  # Give it stretch priority

        # Buttons (level selection + controls)
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        # Level selection buttons (only current level will be visible)
        self.level1_btn = QPushButton("Level 1")
        self.level1_btn.setMinimumHeight(45)
        self.level1_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.level1_btn.clicked.connect(lambda: self.set_level_and_update(0))

        self.level2_btn = QPushButton("Level 2")
        self.level2_btn.setMinimumHeight(45)
        self.level2_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.level2_btn.clicked.connect(lambda: self.set_level_and_update(1))

        self.level3_btn = QPushButton("Level 3")
        self.level3_btn.setMinimumHeight(45)
        self.level3_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.level3_btn.clicked.connect(lambda: self.set_level_and_update(2))

        # Add all level buttons to layout
        btn_layout.addWidget(self.level1_btn)
        btn_layout.addWidget(self.level2_btn)
        btn_layout.addWidget(self.level3_btn)

        # Next Level button (hidden by default, shown when goal is reached)
        self.next_level_btn = QPushButton("➡️ NEXT LEVEL")
        self.next_level_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.next_level_btn.setMinimumHeight(55)
        self.next_level_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #10B981, stop: 0.3 #059669, 
                                          stop: 0.7 #047857, stop: 1 #065F46);
                color: white;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 15px;
                padding: 15px 30px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #34D399, stop: 0.3 #10B981, 
                                          stop: 0.7 #059669, stop: 1 #047857);
                border: 3px solid rgba(255, 255, 255, 0.4);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #059669, stop: 0.3 #047857, 
                                          stop: 0.7 #065F46, stop: 1 #064E3B);
            }
            QPushButton:disabled {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #9CA3AF, stop: 0.3 #6B7280, 
                                          stop: 0.7 #4B5563, stop: 1 #374151);
                color: #D1D5DB;
                border: 3px solid rgba(255, 255, 255, 0.1);
            }
        """)
        self.next_level_btn.clicked.connect(self.go_to_next_level)
        # Keep enabled so users can skip levels
        btn_layout.addWidget(self.next_level_btn)

        # Previous Level button
        self.prev_level_btn = QPushButton("⬅️ PREVIOUS")
        self.prev_level_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.prev_level_btn.setMinimumHeight(55)
        self.prev_level_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #FCD34D, stop: 0.3 #F59E0B, 
                                          stop: 0.7 #D97706, stop: 1 #B45309);
                color: white;
                border-radius: 12px;
                padding: 12px;
                border: 3px solid rgba(255, 255, 255, 0.3);
                font-weight: bold;
                text-transform: uppercase;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #FBBF24, stop: 0.3 #F59E0B, 
                                          stop: 0.7 #D97706, stop: 1 #B45309);
                border: 3px solid rgba(255, 255, 255, 0.4);
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #D97706, stop: 0.3 #B45309, 
                                          stop: 0.7 #92400E, stop: 1 #78350F);
            }
            QPushButton:disabled {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #9CA3AF, stop: 0.3 #6B7280, 
                                          stop: 0.7 #4B5563, stop: 1 #374151);
                color: #D1D5DB;
                border: 3px solid rgba(255, 255, 255, 0.1);
            }
        """)
        self.prev_level_btn.clicked.connect(self.go_to_prev_level)
        self.prev_level_btn.setEnabled(False)  # Disabled on level 1
        btn_layout.addWidget(self.prev_level_btn)

        # Restart and back buttons (controls)
        self.restart_btn = QPushButton("🔄 RESTART")
        self.restart_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.restart_btn.setMinimumHeight(55)
        self.restart_btn.clicked.connect(self.restart_game)

        self.back_btn = QPushButton("← BACK TO RULES")
        self.back_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.back_btn.setMinimumHeight(55)
        self.back_btn.clicked.connect(self.main_window.show_start_screen)

        btn_layout.addWidget(self.restart_btn)
        btn_layout.addWidget(self.back_btn)
        layout.addLayout(btn_layout)

        # Initially show only level 1 button
        self.update_level_buttons_visibility()

        self.setLayout(layout)

        # Elegant game background
        self.setStyleSheet("""
            GameScreen {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #f8fafc, stop: 0.3 #e2e8f0,
                                          stop: 0.7 #cbd5e1, stop: 1 #94a3b8);
            }
        """)

    def restart_game(self):
        self.game.reset_game()
        # Next level button stays enabled for level skipping

    def go_to_next_level(self):
        """Advance to the next level."""
        current_level = self.game.current_level
        next_level = current_level + 1
        
        if next_level < len(self.game.levels):
            self.set_level_and_update(next_level)
            # Button stays enabled for level skipping
        else:
            # If already at last level, show completion message
            print("🎉 CONGRATULATIONS! You completed all levels! 🎉")

    def go_to_prev_level(self):
        """Go back to the previous level."""
        current_level = self.game.current_level
        prev_level = current_level - 1
        
        if prev_level >= 0:
            self.set_level_and_update(prev_level)
            # Button stays enabled for level skipping

    def update_level_buttons_visibility(self):
        """Show only the current level button, hide others. Update prev and next button states."""
        current_level = self.game.current_level
        self.level1_btn.setVisible(current_level == 0)
        self.level2_btn.setVisible(current_level == 1)
        self.level3_btn.setVisible(current_level == 2)
        
        # Enable/disable previous level button based on current level
        self.prev_level_btn.setEnabled(current_level > 0)
        
        # Enable/disable next level button based on current level
        self.next_level_btn.setEnabled(current_level < len(self.game.levels) - 1)

    def set_level_and_update(self, idx):
        """Set level on MazeGame and update buttons."""
        self.game.set_level(idx)
        # Update button visibility to show only current level
        self.update_level_buttons_visibility()
        # Next level button state managed by update_level_buttons_visibility


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("🎮 Ball Maze Game")
        self.setMinimumSize(600, 700)  # Minimum size for usability
        self.resize(800, 900)  # Default starting size

        # Set up stacked widget for different screens
        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        # Create screens
        self.welcome_screen = WelcomeScreen(self)
        self.control_mode_screen = ControlModeScreen(self)
        self.start_screen_hand = None  # Will be created when mode is selected
        self.start_screen_eye = None
        self.start_screen_head = None
        self.game_screen = None
        self.current_control_mode = None

        # Add welcome screen to stack
        self.stacked_widget.addWidget(self.welcome_screen)
        self.stacked_widget.addWidget(self.control_mode_screen)

        # Start with the welcome screen
        self.stacked_widget.setCurrentWidget(self.welcome_screen)

        # Elegant main window styling
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 1,
                                          stop: 0 #f8fafc, stop: 0.3 #e2e8f0,
                                          stop: 0.7 #cbd5e1, stop: 1 #94a3b8);
            }
        """)

    def show_rules_screen(self, control_mode):
        """Show rules screen based on selected control mode"""
        self.current_control_mode = control_mode
        
        if control_mode == 'hand':
            if self.start_screen_hand is None:
                self.start_screen_hand = StartScreen(self, 'hand')
                self.stacked_widget.addWidget(self.start_screen_hand)
            self.stacked_widget.setCurrentWidget(self.start_screen_hand)
        elif control_mode == 'eye':
            if self.start_screen_eye is None:
                self.start_screen_eye = StartScreen(self, 'eye')
                self.stacked_widget.addWidget(self.start_screen_eye)
            self.stacked_widget.setCurrentWidget(self.start_screen_eye)
        else:  # head
            if self.start_screen_head is None:
                self.start_screen_head = StartScreen(self, 'head')
                self.stacked_widget.addWidget(self.start_screen_head)
            self.stacked_widget.setCurrentWidget(self.start_screen_head)

    def start_game(self, control_mode):
        """Start the game with the selected control mode"""
        self.current_control_mode = control_mode
        
        # Create game screen if not exists or if mode changed
        if self.game_screen is None or self.game_screen.game.control_mode != control_mode:
            if self.game_screen is not None:
                # Stop old game
                self.game_screen.game.stop_camera()
                self.stacked_widget.removeWidget(self.game_screen)
            
            self.game_screen = GameScreen(self, control_mode)
            self.stacked_widget.addWidget(self.game_screen)
        
        self.stacked_widget.setCurrentWidget(self.game_screen)
        self.game_screen.game.start_camera()

    def show_start_screen(self):
        """Return to the appropriate start screen"""
        if self.game_screen:
            self.game_screen.game.stop_camera()
        
        if self.current_control_mode == 'hand' and self.start_screen_hand:
            self.stacked_widget.setCurrentWidget(self.start_screen_hand)
        elif self.current_control_mode == 'eye' and self.start_screen_eye:
            self.stacked_widget.setCurrentWidget(self.start_screen_eye)
        elif self.current_control_mode == 'head' and self.start_screen_head:
            self.stacked_widget.setCurrentWidget(self.start_screen_head)
        else:
            self.stacked_widget.setCurrentWidget(self.control_mode_screen)
    
    def show_mode_selection(self):
        """Return to the control mode selection screen"""
        if self.game_screen:
            self.game_screen.game.stop_camera()
        self.stacked_widget.setCurrentWidget(self.control_mode_screen)
    
    def show_control_mode_selection(self):
        """Navigate from welcome screen to control mode selection"""
        self.stacked_widget.setCurrentWidget(self.control_mode_screen)
    
    def show_welcome_screen(self):
        """Return to welcome screen"""
        if self.game_screen:
            self.game_screen.game.stop_camera()
        self.stacked_widget.setCurrentWidget(self.welcome_screen)

    def show_win_message(self):
        # Just print message, button is always enabled for skipping
        print("🎉✨ FANTASTIC! YOU'VE CONQUERED THE MAZE! ✨🎉")

    def closeEvent(self, event):
        # Clean up camera when closing
        if hasattr(self, 'game_screen') and self.game_screen:
            self.game_screen.game.stop_camera()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())