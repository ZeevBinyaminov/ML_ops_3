from nimbus.common.settings import env


def make_provider(llm_cfg: dict):
    provider = env("LLM_PROVIDER", llm_cfg.get("provider", "openai_compat"))
    if provider == "fake":
        from nimbus.agent.llm.fake import FakeProvider

        return FakeProvider(llm_cfg)
    from nimbus.agent.llm.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(llm_cfg)
