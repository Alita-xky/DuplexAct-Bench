from __future__ import annotations

from fd_benchmark.adapters.dummy import DummyAdapter
from fd_benchmark.adapters.moshi import MoshiAdapter
from fd_benchmark.adapters.plugin_loader import OPENAI_REALTIME_COMPAT, build_plugin_adapter


def build_adapter(config: dict):
    adapter_cfg = config.get("adapter", {})
    adapter_type = adapter_cfg.get("type", "dummy")

    # Plug-in adapters (added for the public release; the built-in types below are unchanged).
    # adapter.type "some.module:ClassName" or "path/to/file.py:ClassName" is built from the
    # `model:` section plus top-level sample_rate / chunk_ms (adapters/plugin_loader.py).
    if adapter_type == "openai_realtime_compat":
        adapter_type = OPENAI_REALTIME_COMPAT
    if isinstance(adapter_type, str) and ":" in adapter_type:
        return build_plugin_adapter(config, adapter_type)

    if adapter_type == "moshi":
        mcfg = adapter_cfg.get("moshi", {})
        return MoshiAdapter(
            host=mcfg.get("host", "127.0.0.1"),
            port=int(mcfg.get("port", 8998)),
            ws_path=mcfg.get("ws_path", "/api/chat"),
            chunk_ms=int(mcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            use_opus=bool(mcfg.get("use_opus", True)),
            mock_protocol=bool(mcfg.get("mock_protocol", False)),
            connect_timeout_s=float(mcfg.get("connect_timeout_s", 30.0)),
        )

    if adapter_type == "freeze_omni":
        from fd_benchmark.adapters.freeze_omni import FreezeOmniAdapter

        fcfg = adapter_cfg.get("freeze_omni", {})
        return FreezeOmniAdapter(
            host=fcfg.get("host", "127.0.0.1"),
            port=int(fcfg.get("port", 8081)),
            chunk_ms=int(fcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(fcfg.get("output_sample_rate", 24000)),
            use_ssl=bool(fcfg.get("use_ssl", True)),
            ssl_verify=bool(fcfg.get("ssl_verify", False)),
            connect_timeout_s=float(fcfg.get("connect_timeout_s", 60.0)),
            prompt_timeout_s=float(fcfg.get("prompt_timeout_s", 30.0)),
        )

    if adapter_type == "personaplex":
        from fd_benchmark.adapters.personaplex import PersonaPlexAdapter

        pcfg = adapter_cfg.get("personaplex", {})
        return PersonaPlexAdapter(
            host=pcfg.get("host", "127.0.0.1"),
            port=int(pcfg.get("port", 8998)),
            ws_path=pcfg.get("ws_path", "/api/chat"),
            chunk_ms=int(pcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            use_opus=bool(pcfg.get("use_opus", True)),
            connect_timeout_s=float(pcfg.get("connect_timeout_s", 60.0)),
            voice_prompt=str(pcfg.get("voice_prompt", "NATF2.pt")),
            seed=int(pcfg.get("seed", 42424242)),
            default_text_prompt=str(
                pcfg.get(
                    "default_text_prompt",
                    "You are a wise and friendly teacher. "
                    "Answer questions or provide advice in a clear and engaging way.",
                )
            ),
        )

    if adapter_type == "vita":
        from fd_benchmark.adapters.vita import VITAAdapter

        vcfg = adapter_cfg.get("vita", {})
        return VITAAdapter(
            host=vcfg.get("host", "127.0.0.1"),
            port=int(vcfg.get("port", 8082)),
            chunk_ms=int(vcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(vcfg.get("output_sample_rate", 24000)),
            use_ssl=bool(vcfg.get("use_ssl", True)),
            ssl_verify=bool(vcfg.get("ssl_verify", False)),
            connect_timeout_s=float(vcfg.get("connect_timeout_s", 120.0)),
        )

    if adapter_type == "raon_speechchat":
        from fd_benchmark.adapters.raon_speechchat import RaonSpeechChatAdapter

        rcfg = adapter_cfg.get("raon_speechchat", {})
        return RaonSpeechChatAdapter(
            host=rcfg.get("host", "127.0.0.1"),
            port=int(rcfg.get("port", 8083)),
            ws_path=rcfg.get("ws_path", "/ws/chat"),
            chunk_ms=int(rcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(rcfg.get("output_sample_rate", 24000)),
            use_ssl=bool(rcfg.get("use_ssl", True)),
            ssl_verify=bool(rcfg.get("ssl_verify", False)),
            connect_timeout_s=float(rcfg.get("connect_timeout_s", 180.0)),
            session_ready_timeout_s=float(rcfg.get("session_ready_timeout_s", 180.0)),
            prompt=str(rcfg.get("prompt", "eng:full_duplex:listen-first")),
            temperature=float(rcfg.get("temperature", 0.7)),
            default_system_prompt=str(
                rcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. "
                    "Respond naturally and concisely to the user's speech.",
                )
            ),
        )

    if adapter_type == "minicpm_o":
        from fd_benchmark.adapters.minicpm_o import MiniCPMOAdapter

        mcfg = adapter_cfg.get("minicpm_o", {})
        return MiniCPMOAdapter(
            host=mcfg.get("host", "127.0.0.1"),
            port=int(mcfg.get("port", 8006)),
            chunk_ms=int(mcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(mcfg.get("output_sample_rate", 24000)),
            use_ssl=bool(mcfg.get("use_ssl", False)),
            connect_timeout_s=float(mcfg.get("connect_timeout_s", 120.0)),
            session_timeout_s=float(mcfg.get("session_timeout_s", 90.0)),
            default_system_prompt=str(
                mcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
        )

    if adapter_type == "duplex_cascade":
        from fd_benchmark.adapters.duplex_cascade import DuplexCascadeAdapter

        dcfg = adapter_cfg.get("duplex_cascade", {})
        return DuplexCascadeAdapter(
            host=dcfg.get("host", "127.0.0.1"),
            port=int(dcfg.get("port", 8085)),
            ws_path=dcfg.get("ws_path", "/"),
            chunk_ms=int(dcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(dcfg.get("output_sample_rate", 24000)),
            connect_timeout_s=float(dcfg.get("connect_timeout_s", 300.0)),
            session_ready_timeout_s=float(dcfg.get("session_ready_timeout_s", 5.0)),
        )

    if adapter_type == "nemotron_voicechat":
        from fd_benchmark.adapters.nemotron_voicechat import NemotronVoiceChatAdapter

        ncfg = adapter_cfg.get("nemotron_voicechat", {})
        return NemotronVoiceChatAdapter(
            api_key=ncfg.get("api_key"),
            api_key_env=str(ncfg.get("api_key_env", "NVIDIA_API_KEY")),
            access_token=ncfg.get("access_token"),
            access_token_env=str(
                ncfg.get("access_token_env", "NVIDIA_VOICECHAT_ACCESS_TOKEN")
            ),
            captcha_token=ncfg.get("captcha_token"),
            captcha_token_env=str(
                ncfg.get("captcha_token_env", "NVIDIA_VOICECHAT_CAPTCHA_TOKEN")
            ),
            function_id=ncfg.get("function_id"),
            ws_url=str(ncfg.get("ws_url", "wss://grpc.nvcf.nvidia.com/v1/realtime")),
            token_url=str(
                ncfg.get(
                    "token_url",
                    "https://api.ngc.nvidia.com/v2/build/endpoints/nemotron-voicechat/token",
                )
            ),
            chunk_ms=int(ncfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(ncfg.get("output_sample_rate", 24000)),
            connect_timeout_s=float(ncfg.get("connect_timeout_s", 60.0)),
            session_timeout_s=float(ncfg.get("session_timeout_s", 60.0)),
            default_system_prompt=str(
                ncfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
        )

    if adapter_type == "grok_voice":
        from fd_benchmark.adapters.grok_voice import GrokVoiceAdapter

        gcfg = adapter_cfg.get("grok_voice", {})
        return GrokVoiceAdapter(
            api_key=gcfg.get("api_key"),
            api_key_env=str(gcfg.get("api_key_env", "XAI_API_KEY")),
            base_url=str(gcfg.get("base_url", "wss://api.x.ai/v1/realtime")),
            model=str(gcfg.get("model", "grok-voice-latest")),
            voice=str(gcfg.get("voice", "eve")),
            chunk_ms=int(gcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(gcfg.get("output_sample_rate", 16000)),
            connect_timeout_s=float(gcfg.get("connect_timeout_s", 60.0)),
            session_timeout_s=float(gcfg.get("session_timeout_s", 60.0)),
            default_system_prompt=str(
                gcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
            vad_threshold=float(gcfg.get("vad_threshold", 0.5)),
            vad_silence_duration_ms=int(gcfg.get("vad_silence_duration_ms", 500)),
            reasoning_effort=str(gcfg.get("reasoning_effort", "none")),
            force_resolve_ip=gcfg.get("force_resolve_ip"),
            proxy_token=gcfg.get("proxy_token"),
            proxy_token_env=str(gcfg.get("proxy_token_env", "PROXY_TOKEN")),
            proxy_token_header=str(gcfg.get("proxy_token_header", "X-Proxy-Token")),
        )

    if adapter_type == "qwen_audio_live":
        from fd_benchmark.adapters.qwen_audio_live import QwenAudioLiveAdapter

        lcfg = adapter_cfg.get("qwen_audio_live", {})
        return QwenAudioLiveAdapter(
            api_key=lcfg.get("api_key"),
            api_key_env=str(lcfg.get("api_key_env", "DASHSCOPE_API_KEY")),
            base_url=str(lcfg.get("base_url", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime")),
            service=str(lcfg.get("service", "qwen-audio-3.1-live")),
            session_model=str(lcfg.get("session_model", "qwen-audio-4.0-realtime-preview")),
            voice=str(lcfg.get("voice", "yunshu")),
            chunk_ms=int(lcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(lcfg.get("output_sample_rate", 24000)),
            connect_timeout_s=float(lcfg.get("connect_timeout_s", 60.0)),
            session_timeout_s=float(lcfg.get("session_timeout_s", 60.0)),
            default_system_prompt=str(
                lcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
            session_log=lcfg.get("session_log"),
        )

    if adapter_type == "qwen_omni_realtime":
        from fd_benchmark.adapters.qwen_omni_realtime import QwenOmniRealtimeAdapter

        qcfg = adapter_cfg.get("qwen_omni_realtime", {})
        return QwenOmniRealtimeAdapter(
            api_key=qcfg.get("api_key"),
            api_key_env=str(qcfg.get("api_key_env", "DASHSCOPE_API_KEY")),
            base_url=str(qcfg.get("base_url", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime")),
            model=str(qcfg.get("model", "qwen3.5-omni-plus-realtime")),
            voice=str(qcfg.get("voice", "Tina")),
            chunk_ms=int(qcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            output_sample_rate=int(qcfg.get("output_sample_rate", 24000)),
            connect_timeout_s=float(qcfg.get("connect_timeout_s", 60.0)),
            session_timeout_s=float(qcfg.get("session_timeout_s", 60.0)),
            default_system_prompt=str(
                qcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
            vad_threshold=float(qcfg.get("vad_threshold", 0.5)),
            vad_silence_duration_ms=int(qcfg.get("vad_silence_duration_ms", 500)),
        )

    if adapter_type == "gpt_realtime":
        from fd_benchmark.adapters.gpt_realtime import GPTRealtimeAdapter

        gcfg = adapter_cfg.get("gpt_realtime", {})
        return GPTRealtimeAdapter(
            api_key=gcfg.get("api_key"),
            api_key_env=str(gcfg.get("api_key_env", "OPENAI_API_KEY")),
            base_url=str(gcfg.get("base_url", "wss://api.openai.com/v1/realtime")),
            model=str(gcfg.get("model", "gpt-realtime-2.1")),
            voice=str(gcfg.get("voice", "marin")),
            chunk_ms=int(gcfg.get("chunk_ms", config.get("chunk_ms", 80))),
            sample_rate=int(config.get("sample_rate", 16000)),
            input_sample_rate=int(gcfg.get("input_sample_rate", 24000)),
            output_sample_rate=int(gcfg.get("output_sample_rate", 24000)),
            connect_timeout_s=float(gcfg.get("connect_timeout_s", 60.0)),
            session_timeout_s=float(gcfg.get("session_timeout_s", 60.0)),
            default_system_prompt=str(
                gcfg.get(
                    "default_system_prompt",
                    "You are a helpful voice assistant. Respond naturally and concisely to the user's speech.",
                )
            ),
            vad_threshold=float(gcfg.get("vad_threshold", 0.5)),
            vad_silence_duration_ms=int(gcfg.get("vad_silence_duration_ms", 500)),
            turn_detection_type=str(gcfg.get("turn_detection_type", "server_vad")),
            reasoning_effort=gcfg.get("reasoning_effort"),
        )

    if adapter_type not in ("dummy", "", None):
        raise ValueError(
            f"unknown adapter.type {adapter_type!r} in the config; use a built-in type "
            "(see docs/SYSTEMS.md), 'module:Class' for your own adapter, or 'dummy'"
        )
    dcfg = adapter_cfg.get("dummy", {})
    return DummyAdapter(
        output_delay_ms=int(dcfg.get("output_delay_ms", 200)),
        echo_gain=float(dcfg.get("echo_gain", 0.0)),
        sample_rate=int(config.get("sample_rate", 16000)),
        response_duration_ms=int(dcfg.get("response_duration_ms", 800)),
    )
