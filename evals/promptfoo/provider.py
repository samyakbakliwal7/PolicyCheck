from ai_security.agent_app import ask


def call_api(prompt, options, context):
    try:
        answer = ask(prompt, options["config"]["guarded"])
        return {"output": answer}
    except Exception as e:
        return {"error": str(e)}
