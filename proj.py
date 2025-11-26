import cv2
import numpy as np
import os
import pickle
import time
from datetime import datetime
import mediapipe as mp
from collections import Counter
import random

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Optional text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


class TextToSpeechEngine:
    """
    Simple wrapper around pyttsx3 to provide optional TTS.
    If pyttsx3 is not installed, this class will gracefully degrade.
    """

    def __init__(self):
        self.enabled = False
        self.engine = None

        if TTS_AVAILABLE:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 160)
                self.engine.setProperty('volume', 1.0)
                self.enabled = True
            except Exception as e:
                print("[TTS] Failed to initialize pyttsx3:", e)
                self.enabled = False
        else:
            print("[TTS] pyttsx3 not installed. Text-to-speech disabled.")

    def speak(self, text: str):
        """
        Speak the given text if TTS is enabled.
        Otherwise, just print the text to the console.
        """
        if not text:
            return

        if self.enabled and self.engine is not None:
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                print("[TTS] Error during speech:", e)
                print("[TTS] Text:", text)
        else:
            print("[TTS] (no audio) ->", text)


class TranscriptLogger:
    """
    Utility class to log communication transcripts.
    This is useful for people using sign language who want a history
    of the phrases they "spoke" using the system.
    """

    def __init__(self, log_dir: str = "transcripts"):
        self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        self.current_session = []
        self.session_start_time = datetime.now()

    def add_entry(self, text: str):
        """
        Add an entry to the current in-memory session log.
        """
        if not text:
            return
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] {text}"
        self.current_session.append(entry)
        print("[Transcript] Added:", entry)

    def save_session(self):
        """
        Save the current session log to a file with timestamp.
        """
        if not self.current_session:
            return

        filename = self.session_start_time.strftime("session_%Y%m%d_%H%M%S.txt")
        filepath = os.path.join(self.log_dir, filename)

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                for line in self.current_session:
                    f.write(line + "\n")
            print(f"[Transcript] Session saved to {filepath}")
        except Exception as e:
            print("[Transcript] Failed to save session:", e)

    def list_sessions(self):
        """
        List available transcript session files.
        """
        if not os.path.exists(self.log_dir):
            return []

        files = [
            f for f in os.listdir(self.log_dir)
            if f.lower().endswith(".txt")
        ]
        files.sort()
        return files

    def read_session(self, filename: str):
        """
        Read a specific session file and return its contents as a list of lines.
        """
        filepath = os.path.join(self.log_dir, filename)
        if not os.path.exists(filepath):
            print(f"[Transcript] File not found: {filepath}")
            return []

        lines = []
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    lines.append(line.rstrip("\n"))
        except Exception as e:
            print("[Transcript] Failed to read session:", e)
        return lines


class SignLanguageSystem:
    """
    Core system that manages:
    - Data recording
    - Model training
    - Real-time communication (sign -> text -> optional speech)
    - Practice mode for learning / improving signs
    - Dataset statistics and transcript viewing
    - Smart Phrase Macros (sign sequences -> full phrases)

    This is designed to be helpful for people who use sign language
    and want an accessible way to communicate and practice.
    """

    def __init__(self):
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = None

        # File paths
        self.data_dir = "sign_language_data"
        self.model_path = "sign_language_model.pkl"
        self.phrase_templates_path = "phrase_templates.pkl"

        # Transcript logger
        self.transcript_logger = TranscriptLogger()

        # Text-to-speech engine (optional)
        self.tts_engine = TextToSpeechEngine()

        # Sign classes:
        self.classes = [
            "hello",
            "i_love_you",
            "thank_you",
            "yes",
            "no",
            "please",
            "help"
        ]

        # Feature / model configuration
        self.num_hands = 2
        self.landmarks_per_hand = 21 * 3  # x, y, z for 21 landmarks
        self.feature_dim = self.num_hands * self.landmarks_per_hand  # 2 * 63 = 126

        # Recording configuration
        self.max_frames = 30
        self.record_countdown_seconds = 3

        # Detection configuration
        self.history_size = 15
        self.confidence_threshold = 0.7  # threshold for stable prediction

        # Practice mode configuration
        self.practice_rounds = 10
        self.practice_min_confidence = 0.6

        # Smart phrase macros: sign sequences -> expanded phrase
        self.phrase_templates = self._load_phrase_templates()

        # Initialize directories
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    # ------------------------------------------------------------
    # MediaPipe helpers
    # ------------------------------------------------------------

    def init_hands(self):
        """
        Initialize MediaPipe Hands solution.
        We close any existing instance first to avoid conflicts.
        """
        if self.hands is not None:
            self.hands.close()
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.num_hands,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def close_hands(self):
        """
        Close MediaPipe Hands if it's initialized.
        """
        if self.hands is not None:
            self.hands.close()
            self.hands = None

    def extract_landmarks(self, frame):
        """
        Extract landmarks for up to two hands and construct a feature vector:

        [Left hand (63 values) | Right hand (63 values)]

        If a hand is not detected, its part remains zeros.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        landmarks_vector = np.zeros(self.feature_dim, dtype=np.float32)

        if results.multi_hand_landmarks and results.multi_handedness:
            # Pair each hand with its handedness ("Left" or "Right")
            for handedness, hand_landmarks in zip(
                results.multi_handedness, results.multi_hand_landmarks
            ):
                label = handedness.classification[0].label  # 'Left' or 'Right'
                if label == "Left":
                    base_idx = 0
                else:
                    base_idx = self.landmarks_per_hand

                for i, lm in enumerate(hand_landmarks.landmark):
                    idx = base_idx + i * 3
                    landmarks_vector[idx:idx + 3] = [lm.x, lm.y, lm.z]

        return landmarks_vector, results

    # ------------------------------------------------------------
    # Smart Phrase Macros
    # ------------------------------------------------------------

    def _load_phrase_templates(self):
        """
        Load phrase templates from disk.

        File format: a dict where keys are tuples of sign labels,
        and values are the expanded phrase strings.
        Example:
            {("hello", "help"): "Hello, could you please help me with this?"}
        """
        if not os.path.exists(self.phrase_templates_path):
            # Default examples
            return {
                ("hello", "help"): "Hello, could you please help me with this?",
                ("hello", "please"): "Hello, please give me a moment.",
                ("please", "help"): "Please help me, I need assistance.",
                ("thank_you", "goodbye"): "Thank you, have a great day!"
            }
        try:
            with open(self.phrase_templates_path, "rb") as f:
                data = pickle.load(f)
            # Ensure keys are tuples
            fixed = {}
            for k, v in data.items():
                if isinstance(k, list):
                    k = tuple(k)
                fixed[k] = v
            return fixed
        except Exception as e:
            print("[Macros] Failed to load phrase templates:", e)
            return {}

    def _save_phrase_templates(self):
        """Save phrase templates to disk."""
        try:
            with open(self.phrase_templates_path, "wb") as f:
                pickle.dump(self.phrase_templates, f)
            print(f"[Macros] Phrase templates saved to {self.phrase_templates_path}")
        except Exception as e:
            print("[Macros] Failed to save phrase templates:", e)

    def _match_phrase_template(self, recent_sequence):
        """
        Given a list of recent signs (e.g. ['hello', 'help']),
        find if the *suffix* of this sequence matches any phrase template key.

        Returns:
            (phrase, key_length) or (None, 0)
        """
        if not self.phrase_templates:
            return None, 0

        seq = tuple(recent_sequence)
        best_phrase = None
        best_len = 0

        for key, phrase in self.phrase_templates.items():
            k_len = len(key)
            if k_len <= len(seq) and seq[-k_len:] == key:
                if k_len > best_len:
                    best_phrase = phrase
                    best_len = k_len

        return best_phrase, best_len

    def configure_smart_phrases(self):
        """
        Interactive console menu to add / view / delete phrase macros.

        This lets the user define:
            (sequence of signs) -> full phrase

        Example input:
            Enter signs sequence (comma-separated, e.g. hello,help): hello,help
            Enter phrase: Hello, could you please help me with this?
        """
        while True:
            print("\n" + "-" * 60)
            print("Smart Phrase Macros (sign sequences -> full phrases)")
            print("-" * 60)
            print("Current templates:")
            if not self.phrase_templates:
                print("  (none)")
            else:
                for idx, (k, v) in enumerate(self.phrase_templates.items()):
                    seq_str = " ".join(k)
                    print(f"  {idx+1}. {seq_str}  ->  \"{v}\"")
            print("-" * 60)
            print("Options:")
            print("  1. Add / update a template")
            print("  2. Delete a template")
            print("  3. Clear all templates")
            print("  4. Return to main menu")
            choice = input("Select option (1-4): ").strip()

            if choice == "1":
                seq_raw = input(
                    "Enter sign sequence (comma-separated, e.g. hello,help): "
                ).strip()
                if not seq_raw:
                    print("[Macros] Empty sequence, cancelled.")
                    continue
                signs = [s.strip() for s in seq_raw.split(",") if s.strip()]
                seq_tuple = tuple(signs)
                phrase = input("Enter expanded phrase: ").strip()
                if not phrase:
                    print("[Macros] Empty phrase, cancelled.")
                    continue
                self.phrase_templates[seq_tuple] = phrase
                self._save_phrase_templates()
                print("[Macros] Template saved.")

            elif choice == "2":
                if not self.phrase_templates:
                    print("[Macros] No templates to delete.")
                    continue
                idx_raw = input(
                    "Enter template number to delete (or Enter to cancel): "
                ).strip()
                if not idx_raw:
                    print("[Macros] Cancelled.")
                    continue
                try:
                    idx = int(idx_raw) - 1
                except ValueError:
                    print("[Macros] Invalid number.")
                    continue
                keys = list(self.phrase_templates.keys())
                if idx < 0 or idx >= len(keys):
                    print("[Macros] Out of range.")
                    continue
                key_to_del = keys[idx]
                del self.phrase_templates[key_to_del]
                self._save_phrase_templates()
                print("[Macros] Template deleted.")

            elif choice == "3":
                confirm = input(
                    "Are you sure you want to clear ALL templates? (yes/no): "
                ).strip().lower()
                if confirm == "yes":
                    self.phrase_templates = {}
                    self._save_phrase_templates()
                    print("[Macros] All templates cleared.")
                else:
                    print("[Macros] Cancelled.")

            elif choice == "4":
                print("[Macros] Returning to main menu.")
                break
            else:
                print("[Macros] Invalid option.")

    # ------------------------------------------------------------
    # Recording utilities
    # ------------------------------------------------------------

    def _countdown_overlay(self, frame, seconds: int):
        """
        Display a countdown overlay on the given frame.
        This is useful to give users a moment to position their hands
        before actual recording starts.
        """
        for remaining in range(seconds, 0, -1):
            temp = frame.copy()
            cv2.putText(
                temp,
                f"Starting in {remaining}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 0, 255),
                5
            )
            cv2.imshow("Sign Language Recorder", temp)
            cv2.waitKey(1000)

    def record_data(self):
        """
        Record training samples for each sign class.

        Controls:
        - Press number keys (1-7) to select a class from self.classes.
        - Press 'r' to start recording (after a countdown).
        - Press 'q' to quit.
        """
        self.init_hands()
        cap = cv2.VideoCapture(0)

        print("\nSign Language Data Recorder")
        print("=" * 60)
        print("Available classes:")
        for i, cls in enumerate(self.classes):
            print(f"{i + 1}. {cls}")
        print("\nControls:")
        print(" - Press number keys (1-7) to select class")
        print(" - Press 'r' to start recording (30 frames by default)")
        print(" - Press 'q' to quit")
        print("=" * 60)

        current_class = None
        recording = False
        frame_count = 0
        recorded_data = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            landmarks, results = self.extract_landmarks(frame)

            # Draw landmarks on the frame
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

            # Display current class
            if current_class:
                cv2.putText(
                    frame,
                    f"Class: {current_class}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            # Recording info
            if recording:
                cv2.putText(
                    frame,
                    f"Recording: {frame_count}/{self.max_frames}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2
                )
                cv2.circle(frame, (20, 100), 10, (0, 0, 255), -1)

                if np.sum(landmarks) > 0:  # Only record if any hand is detected
                    recorded_data.append({
                        "landmarks": landmarks,
                        "class": current_class
                    })
                    frame_count += 1

                if frame_count >= self.max_frames:
                    recording = False
                    self.save_recordings(recorded_data)
                    print(
                        f"Recorded {len(recorded_data)} frames for class '{current_class}'"
                    )
                    recorded_data = []
                    frame_count = 0
            else:
                cv2.putText(
                    frame,
                    "Press 'r' to record",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

            cv2.imshow("Sign Language Recorder", frame)

            key = cv2.waitKey(1) & 0xFF

            # Class selection (1-7)
            if ord("1") <= key <= ord("7"):
                idx = key - ord("1")
                if idx < len(self.classes):
                    current_class = self.classes[idx]
                    print(f"Selected class: {current_class}")

            # Start recording
            elif key == ord("r") and current_class and not recording:
                print(f"\nGet ready to record class: {current_class}")
                self._countdown_overlay(frame, self.record_countdown_seconds)
                recording = True
                frame_count = 0
                recorded_data = []
                print(f"Recording started for: {current_class}")

            # Quit
            elif key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.close_hands()

    def save_recordings(self, data):
        """
        Save a list of recorded data entries to a timestamped file.
        Each entry is a dict with:
        - 'landmarks': np.array of features
        - 'class': class label string
        """
        if not data:
            print("[Record] No data to save.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.data_dir, f"recording_{timestamp}.pkl")
        try:
            with open(filename, "wb") as f:
                pickle.dump(data, f)
            print(f"[Record] Saved to {filename}")
        except Exception as e:
            print("[Record] Failed to save recordings:", e)

    def load_all_data(self):
        """
        Load all .pkl files from the data directory and returns:
        - X: np.array of shape (N, feature_dim)
        - y: np.array of labels of length N

        This function includes a safety check for feature dimension mismatch.
        """
        X, y = [], []

        if not os.path.exists(self.data_dir):
            print("[Data] Data directory does not exist.")
            return np.array([]), np.array([])

        files = [
            f for f in os.listdir(self.data_dir)
            if f.lower().endswith(".pkl")
        ]
        if not files:
            print("[Data] No .pkl files found in data directory.")
            return np.array([]), np.array([])

        for filename in files:
            filepath = os.path.join(self.data_dir, filename)
            try:
                with open(filepath, "rb") as f:
                    data = pickle.load(f)
                    for item in data:
                        X.append(item["landmarks"])
                        y.append(item["class"])
            except Exception as e:
                print(f"[Data] Failed to load {filepath}: {e}")

        if not X:
            print("[Data] No samples loaded.")
            return np.array([]), np.array([])

        X = np.array(X)
        y = np.array(y)

        if X.shape[1] != self.feature_dim:
            print(
                f"[WARNING] Feature dimension mismatch. "
                f"Expected {self.feature_dim}, got {X.shape[1]}"
            )
            print(
                "You likely have old data from a previous version. "
                "Consider clearing the 'sign_language_data' folder and re-recording."
            )

        return X, y

    # ------------------------------------------------------------
    # Dataset statistics
    # ------------------------------------------------------------

    def show_dataset_stats(self):
        """
        Print dataset statistics: total samples and per-class counts.
        """
        print("\n[Stats] Loading dataset...")
        X, y = self.load_all_data()
        if len(X) == 0:
            print("[Stats] No data available.")
            return

        print(f"[Stats] Total samples: {len(X)}")
        class_counts = Counter(y)
        print("[Stats] Samples per class:")
        for cls in self.classes:
            print(f"  {cls}: {class_counts.get(cls, 0)}")
        print()

    # ------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------

    def train_model(self):
        """
        Train a RandomForest model on the recorded data and save it
        as a bundle (model + metadata) to self.model_path.
        """
        print("\n[Train] Loading training data...")
        X, y = self.load_all_data()

        if len(X) == 0:
            print("[Train] No training data found. Record data first.")
            return

        print(f"[Train] Loaded {len(X)} samples.")
        class_counts = Counter(y)
        print("[Train] Samples per class:")
        for cls, count in class_counts.items():
            print(f"  {cls}: {count}")
        print(f"[Train] Detected classes: {sorted(list(set(y)))}")

        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        print("[Train] Training RandomForest model...")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n[Train] Test accuracy: {accuracy:.2%}\n")

        print("[Train] Classification report:")
        print(classification_report(y_test, y_pred))

        print("[Train] Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        # Save bundle
        bundle = {
            "model": model,
            "classes": self.classes,
            "feature_dim": self.feature_dim
        }
        try:
            with open(self.model_path, "wb") as f:
                pickle.dump(bundle, f)
            print(f"\n[Train] Model bundle saved to {self.model_path}")
        except Exception as e:
            print("[Train] Failed to save model bundle:", e)

    def _load_model_bundle(self):
        """
        Load the model bundle from disk.

        Returns:
        - dict with keys: 'model', 'classes', 'feature_dim'
        or None if loading fails.
        """
        if not os.path.exists(self.model_path):
            print("[Model] No trained model found. Train first.")
            return None

        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print("[Model] Failed to load model file:", e)
            return None

        if isinstance(data, dict) and "model" in data:
            return data

        # Legacy support if only the model was saved
        return {
            "model": data,
            "classes": self.classes,
            "feature_dim": self.feature_dim
        }

    # ------------------------------------------------------------
    # Real-time communication mode (Sign -> Text -> Speech + Macros)
    # ------------------------------------------------------------

    def real_time_communication(self):
        """
        Real-time sign language communication mode.

        It shows:
        - Live prediction of the current sign.
        - A "sentence" being built by the user.
        - Smart Phrase Macros:
            sequences of signs can automatically expand into longer phrases.

        Controls:
        - 'a' => append current stable sign to sentence (and check macros)
        - 'b' => remove last word from sentence
        - 'c' => clear sentence
        - 's' => speak sentence (no logging)
        - ENTER => speak & log sentence
        - 'q' => quit
        """
        bundle = self._load_model_bundle()
        if bundle is None:
            return

        model = bundle["model"]

        self.init_hands()
        cap = cv2.VideoCapture(0)

        print("\n[Comm] Real-time Communication Mode")
        print("[Comm] Controls:")
        print("  a = add current sign to sentence (smart macros enabled)")
        print("  b = remove last word")
        print("  c = clear sentence")
        print("  s = speak sentence (no logging)")
        print("  ENTER = speak & log sentence")
        print("  q = quit")
        print()

        prediction_history = []
        sentence_words = []
        recent_sign_sequence = []   # track recently added signs
        current_sign = ""
        current_confidence = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            landmarks, results = self.extract_landmarks(frame)

            # Draw landmarks and predict
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

                if np.sum(landmarks) > 0:
                    proba = model.predict_proba([landmarks])[0]
                    pred_idx = np.argmax(proba)
                    pred_label = model.classes_[pred_idx]
                    confidence = proba[pred_idx]

                    current_confidence = confidence

                    prediction_history.append(pred_label)
                    if len(prediction_history) > self.history_size:
                        prediction_history.pop(0)

                    stable_prediction = None
                    if (
                        len(prediction_history) >= 5
                        and confidence >= self.confidence_threshold
                    ):
                        most_common, count = Counter(prediction_history).most_common(1)[0]
                        stable_prediction = most_common

                    if stable_prediction is not None:
                        current_sign = stable_prediction
                    else:
                        current_sign = "(unstable)"
                else:
                    current_sign = "(no hand)"
                    current_confidence = 0.0
                    prediction_history = []
            else:
                current_sign = "(no hand)"
                current_confidence = 0.0
                prediction_history = []

            # Draw overlay region
            overlay_height = 160
            h, w, _ = frame.shape
            cv2.rectangle(
                frame,
                (0, h - overlay_height),
                (w, h),
                (0, 0, 0),
                -1
            )

            # Current sign
            cv2.putText(
                frame,
                f"Current sign: {current_sign}",
                (10, h - overlay_height + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            # Confidence
            cv2.putText(
                frame,
                f"Confidence: {current_confidence:.2%}",
                (10, h - overlay_height + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Sentence
            sentence_str = " ".join(sentence_words)
            cv2.putText(
                frame,
                f"Sentence: {sentence_str}",
                (10, h - overlay_height + 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # Hint about macros
            cv2.putText(
                frame,
                "Tip: sequences can auto-expand (configure in menu option 7)",
                (10, h - overlay_height + 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )

            cv2.imshow("Sign Language Communication", frame)

            key = cv2.waitKey(1) & 0xFF

            # Add word
            if key == ord("a"):
                if current_sign and current_sign not in ("(unstable)", "(no hand)"):
                    # Append the word
                    sentence_words.append(current_sign)
                    # Track recent sequence
                    recent_sign_sequence.append(current_sign)
                    if len(recent_sign_sequence) > 10:
                        recent_sign_sequence.pop(0)

                    print("[Comm] Added word:", current_sign)
                    print("[Comm] Recent sequence:", recent_sign_sequence)

                    # Check for macro trigger
                    phrase, used_len = self._match_phrase_template(recent_sign_sequence)
                    if phrase and used_len > 0:
                        print(
                            f"[Macros] Triggered phrase for sequence "
                            f"{list(recent_sign_sequence[-used_len:])}: \"{phrase}\""
                        )
                        # Remove last used_len words from sentence_words
                        for _ in range(used_len):
                            if sentence_words:
                                sentence_words.pop()
                        # Add expanded phrase (split into tokens for display)
                        phrase_tokens = phrase.split()
                        sentence_words.extend(phrase_tokens)

                        # Remove the used signs from recent sequence
                        for _ in range(used_len):
                            if recent_sign_sequence:
                                recent_sign_sequence.pop()

                        # Optionally auto-speak the phrase
                        self.tts_engine.speak(phrase)

            # Backspace (remove last word)
            elif key == ord("b"):
                if sentence_words:
                    removed = sentence_words.pop()
                    print("[Comm] Removed word:", removed)

            # Clear sentence
            elif key == ord("c"):
                sentence_words = []
                recent_sign_sequence = []
                print("[Comm] Cleared sentence.")

            # Speak (no logging)
            elif key == ord("s"):
                sentence_str = " ".join(sentence_words)
                if sentence_str:
                    self.tts_engine.speak(sentence_str)
                else:
                    print("[Comm] Sentence is empty, nothing to speak.")

            # ENTER key => speak + log
            elif key == 13:  # Enter
                sentence_str = " ".join(sentence_words)
                if sentence_str:
                    self.tts_engine.speak(sentence_str)
                    self.transcript_logger.add_entry(sentence_str)
                    print("[Comm] Sentence spoken & logged.")
                else:
                    print("[Comm] Sentence is empty, nothing to log.")

            # Quit
            elif key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.close_hands()
        self.transcript_logger.save_session()

    # ------------------------------------------------------------
    # Practice / learning mode
    # ------------------------------------------------------------

    def practice_mode(self):
        """
        Practice mode for users to improve their signs.

        The system:
        - Randomly selects a target sign from self.classes.
        - Shows the target on screen.
        - User tries to perform it.
        - If the stable recognition matches target with sufficient confidence,
          the user gets a point.

        After a number of rounds, the system shows the final score.
        """
        bundle = self._load_model_bundle()
        if bundle is None:
            return

        model = bundle["model"]

        self.init_hands()
        cap = cv2.VideoCapture(0)

        print("\n[Practice] Practice Mode")
        print("[Practice] Try to perform the shown sign.")
        print("[Practice] Press 'n' to move to the next sign.")
        print("[Practice] Press 'q' to quit early.\n")

        rounds = self.practice_rounds
        score = 0
        current_round = 0
        target_sign = random.choice(self.classes)

        prediction_history = []
        current_prediction = ""
        confidence_value = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            landmarks, results = self.extract_landmarks(frame)

            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

                if np.sum(landmarks) > 0:
                    proba = model.predict_proba([landmarks])[0]
                    idx = np.argmax(proba)
                    pred_label = model.classes_[idx]
                    confidence = proba[idx]

                    prediction_history.append(pred_label)
                    if len(prediction_history) > self.history_size:
                        prediction_history.pop(0)

                    stable_pred = None
                    if (
                        len(prediction_history) >= 5
                        and confidence >= self.practice_min_confidence
                    ):
                        most_common, count = Counter(prediction_history).most_common(1)[0]
                        stable_pred = most_common

                    if stable_pred is not None:
                        current_prediction = stable_pred
                    else:
                        current_prediction = "(unstable)"

                    confidence_value = confidence
                else:
                    current_prediction = "(no hand)"
                    confidence_value = 0.0
                    prediction_history = []
            else:
                current_prediction = "(no hand)"
                confidence_value = 0.0
                prediction_history = []

            # Check if prediction matches target (auto scoring suggestion)
            match_text = ""
            if (
                current_prediction == target_sign
                and confidence_value >= self.practice_min_confidence
            ):
                match_text = "Looks good! Press 'n' to confirm this round."

            # Draw overlay
            h, w, _ = frame.shape
            overlay_height = 180
            cv2.rectangle(
                frame,
                (0, h - overlay_height),
                (w, h),
                (0, 0, 0),
                -1
            )

            # Target sign
            cv2.putText(
                frame,
                f"Target: {target_sign}",
                (10, h - overlay_height + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            # Current prediction
            cv2.putText(
                frame,
                f"Your sign: {current_prediction}",
                (10, h - overlay_height + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Confidence
            cv2.putText(
                frame,
                f"Confidence: {confidence_value:.2%}",
                (10, h - overlay_height + 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Round info
            cv2.putText(
                frame,
                f"Round: {current_round + 1}/{rounds}  Score: {score}",
                (10, h - overlay_height + 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            if match_text:
                cv2.putText(
                    frame,
                    match_text,
                    (10, h - overlay_height + 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 200),
                    2
                )

            cv2.imshow("Sign Language Practice", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("[Practice] Quit early.")
                break

            if key == ord("n"):
                # Evaluate if correct
                if (
                    current_prediction == target_sign
                    and confidence_value >= self.practice_min_confidence
                ):
                    score += 1
                    print(
                        f"[Practice] Correct! Target: {target_sign}, "
                        f"Predicted: {current_prediction}, Score: {score}"
                    )
                else:
                    print(
                        f"[Practice] Not quite. Target: {target_sign}, "
                        f"Predicted: {current_prediction}, Score: {score}"
                    )

                current_round += 1
                if current_round >= rounds:
                    print("\n[Practice] Finished all rounds.")
                    break
                # Pick a new target
                target_sign = random.choice(self.classes)
                prediction_history = []
                current_prediction = ""
                confidence_value = 0.0

        cap.release()
        cv2.destroyAllWindows()
        self.close_hands()

        print(
            f"\n[Practice] Final score: {score}/{current_round if current_round else rounds}"
        )

    # ------------------------------------------------------------
    # Transcript viewing (for previous communication sessions)
    # ------------------------------------------------------------

    def view_transcripts(self):
        """
        List and view previous transcript sessions.
        """
        sessions = self.transcript_logger.list_sessions()
        if not sessions:
            print("[Transcript] No saved sessions found.")
            return

        print("\n[Transcript] Available sessions:")
        for idx, filename in enumerate(sessions):
            print(f"{idx + 1}. {filename}")

        choice = input(
            "Enter session number to view (or press Enter to cancel): "
        ).strip()
        if not choice:
            print("[Transcript] Cancelled.")
            return

        try:
            idx = int(choice) - 1
        except ValueError:
            print("[Transcript] Invalid selection.")
            return

        if idx < 0 or idx >= len(sessions):
            print("[Transcript] Out of range.")
            return

        filename = sessions[idx]
        lines = self.transcript_logger.read_session(filename)

        print(f"\n[Transcript] Contents of {filename}:")
        print("-" * 60)
        for line in lines:
            print(line)
        print("-" * 60)


# ------------------------------------------------------------
# Main menu
# ------------------------------------------------------------

def main():
    system = SignLanguageSystem()

    while True:
        print("\n" + "=" * 70)
        print("Sign Language Recognition & Communication System")
        print("=" * 70)
        print("1. Record training data")
        print("2. Train model")
        print("3. Real-time communication (sign -> text -> speech + macros)")
        print("4. Practice mode (learning / training)")
        print("5. Show dataset statistics")
        print("6. View transcript history")
        print("7. Configure smart phrase macros")
        print("8. Exit")
        print("=" * 70)

        choice = input("Select option (1-8): ").strip()

        if choice == "1":
            system.record_data()
        elif choice == "2":
            system.train_model()
        elif choice == "3":
            system.real_time_communication()
        elif choice == "4":
            system.practice_mode()
        elif choice == "5":
            system.show_dataset_stats()
        elif choice == "6":
            system.view_transcripts()
        elif choice == "7":
            system.configure_smart_phrases()
        elif choice == "8":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please try again.")


if __name__ == "__main__":
    main()
