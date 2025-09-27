#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from pynput import keyboard
import numpy as np
import time
import threading

# Global variables to mimic the original script
record_data = False
action = np.array([0.0, 0.0], float)

class KeyboardControllerTest(Node):
    def __init__(self):
        super().__init__('keyboard_test')
        
        # Keyboard state tracking
        self.keys_pressed = set()
        self.push_time = 0
        self.prev_push_time = 0
        
        # Start keyboard listener in separate thread
        self.listener = keyboard.Listener(
            on_press=self.on_key_press,
            on_release=self.on_key_release
        )
        self.listener.start()
        
        # Timer to update action values and display status
        self.timer = self.create_timer(0.1, self.update_actions)  # 10Hz display rate
        
        print("🎮 Keyboard Control Test Started!")
        print("━" * 50)
        print("Controls:")
        print("  W/S: Forward/Backward")
        print("  A/D: Left/Right") 
        print("  Space: Start/Stop Recording")
        print("  ESC: Exit")
        print("━" * 50)
        print("\nStatus Display (updating every 100ms):")

    def on_key_press(self, key):
        global record_data
        
        try:
            # Handle character keys
            if hasattr(key, 'char') and key.char:
                self.keys_pressed.add(key.char.lower())
                
            # Handle special keys
            elif key == keyboard.Key.space:
                self.push_time = time.time()
                dif = self.push_time - self.prev_push_time
                if(dif > 1):  # Debounce - same logic as joystick
                    if(record_data == False):
                        record_data = True
                        print('\033[32m'+'🔴 START RECORDING'+'\033[0m')
                    elif(record_data):
                        record_data = False
                        print('\033[31m'+'⏹️  END RECORDING'+'\033[0m')
                self.prev_push_time = self.push_time
                
            elif key == keyboard.Key.esc:
                print("\n👋 Exiting keyboard test...")
                rclpy.shutdown()
                return False
                
        except AttributeError:
            # Handle special keys that don't have .char
            pass

    def on_key_release(self, key):
        try:
            if hasattr(key, 'char') and key.char:
                self.keys_pressed.discard(key.char.lower())
        except AttributeError:
            pass

    def update_actions(self):
        global action, record_data
        
        # Reset actions
        action[0] = 0.0  # X-axis (left/right)
        action[1] = 0.0  # Y-axis (forward/backward)
        
        # Movement speed (similar to joystick range -1 to 1)
        speed = 1.0
        
        # Update action based on currently pressed keys
        if 'w' in self.keys_pressed:
            action[1] += speed  # Forward
        if 's' in self.keys_pressed:
            action[1] -= speed  # Backward
        if 'a' in self.keys_pressed:
            action[0] -= speed  # Left
        if 'd' in self.keys_pressed:
            action[0] += speed  # Right
            
        # Clamp values to joystick range [-1, 1]
        action[0] = max(-1.0, min(1.0, action[0]))
        action[1] = max(-1.0, min(1.0, action[1]))
        
        # Display current status
        keys_str = ', '.join(sorted(self.keys_pressed)) if self.keys_pressed else "None"
        record_status = "🔴 RECORDING" if record_data else "⚪ IDLE"
        
        # Clear line and print status
        print(f"\r{record_status} | Keys: {keys_str:<10} | Action: [{action[0]:+.1f}, {action[1]:+.1f}]", end="", flush=True)

def main():
    rclpy.init()
    
    try:
        node = KeyboardControllerTest()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main() 