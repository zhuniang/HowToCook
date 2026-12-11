from dataclasses import dataclass
@dataclass
class Config:
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    model: str = "deepseek-flash"
    # def __post_init__(self):
    #     if not self.llm_api_key:
    #         raise(ValueError("请配置llm_api_key"))
    #     if not self.llm_base_url:
    #         raise(ValueError("请配置llm_api_key"))
    def load_env(self):
        from dotenv import load_dotenv
        import os
        load_dotenv()
        self.llm_api_key = os.environ.get("LLM_API_KEY")        
        self.llm_base_url = os.environ.get("LLM_BASE_URL")