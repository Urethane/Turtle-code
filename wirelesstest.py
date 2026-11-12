import time
import requests

# The default IP address of the HiLetgo board in Access Point mode
ESP_IP = "http://192.168.4.1"

def send_signal(state):
    try:
        if state.lower() == "on":
            url = f"{ESP_IP}/led/on"
        else:
            url = f"{ESP_IP}/led/off"
            
        print(f"Sending signal to {url}...")
        response = requests.get(url, timeout=3)
        print(f"Board response: {response.text}")
        
    except requests.exceptions.RequestException as e:
        print(f"Failed to connect to the board. Are you connected to its Wi-Fi? Error: {e}")

# Example: Toggle the LED on and off
if __name__ == "__main__":
    send_signal("on")
    send_signal("off")
