import sys

try:
    from github import Github
    print("PyGithub: OK")
except ImportError:
    print("PyGithub: NOT INSTALLED")

try:
    import requests
    print("requests: OK")
except ImportError:
    print("requests: NOT INSTALLED")

