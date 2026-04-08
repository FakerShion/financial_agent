

import requests

url = "http://127.0.0.1:8000/ask"

data = {
    "user_id": "jade",
    "query": "What is happening with NVIDIA stock recently?"
}
headers = {
    "Content-Type": "application/json",

}

response = requests.post(url, headers= headers, json=data, verify=False)

print(response.content)