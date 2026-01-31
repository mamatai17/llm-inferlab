def instruct(user_text: str) -> str:
    # Model-agnostic simple instruct wrapper
    return f"""You are a helpful assistant.

User: {user_text}
Assistant:"""
