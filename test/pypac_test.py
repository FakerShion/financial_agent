from pypac import get_pac

pac = get_pac(url="https://xgjpac.com/13533287134/223301709.pac")

proxy = pac.find_proxy_for_url("https://api.openai.com", "api.openai.com")

print(proxy)