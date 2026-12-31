"""平台只决定默认负载，用户工作流决定执行哪些动作。"""

from dataclasses import dataclass

PROFILES = ("zit", "k2t", "original", "bf16", "fp8")
MENU = {
    "basic": "基础检查（静态、环境、CPU）",
    "quick": "功能快测（单张小图）",
    "full": "功能验收（含小图预试）",
    "stability": "稳定性（交替运行、释放、回切）",
    "benchmark": "性能基准（首次、复用、分阶段）",
    "custom": "自定义工作流",
}
FLOWS = {
    "prepare": "模型检查与准备",
    "replay": "批量出图并从归档重放",
    "session": "交互调整、切换与回切",
    "lora": "合成适配器叠加与调权",
    "recover": "采样和解码中断后交互重读",
    "decode": "复用潜变量验证解码",
    "attention": "ZIT 注意力后端对照",
}
# 预试、重放、对照均使用同一份公开样例。原版额外要求较大的显存。
DEFAULTS = {
    "prepare": ("zit", "k2t"),
    "quick": ("zit", "k2t", "fp8"),
    "replay": ("zit", "k2t"),
    "session": ("zit", "k2t", "fp8"),
    "lora": ("zit", "k2t", "fp8"),
    "recover": ("k2t",),
    "decode": ("k2t",),
    "attention": ("zit",),
    "stability": ("zit", "k2t"),
    "benchmark": ("k2t", "fp8"),
}


@dataclass(frozen=True)
class Task:
    flow: str
    profiles: tuple[str, ...]
    size: int = 512
    steps: int = 2
    variant: str = ""

    @property
    def name(self) -> str:
        return "-".join(filter(None, (self.flow, *self.profiles, self.variant)))

    @property
    def requirements(self) -> list[str]:
        return sorted(
            {"original" if p == "original" else "zit" if p == "zit" else "k2t" for p in self.profiles}
        )


def plan(names: list[str], platform: str, profiles: list[str] | None, large: bool) -> list[Task]:
    full = "full" in names or "all" in names
    wanted = set(names)
    if full:
        wanted.update(("quick", *FLOWS))
    warm = [flow for flow in ("benchmark", "stability", "replay") if flow in names]
    if warm:
        wanted.add("quick")
    tasks: list[Task] = []
    for flow, choices in DEFAULTS.items():
        if flow not in wanted or flow == "prepare":
            continue
        if flow == "quick" and warm and not full and "quick" not in names:
            choices = tuple(dict.fromkeys(p for key in warm for p in DEFAULTS[key]))
        if full and flow == "quick":
            choices = (*choices, "bf16")
        if profiles:
            if flow in ("decode", "recover", "attention"):
                choices = tuple(p for p in profiles if p in choices)
                if not choices and flow in names:
                    raise ValueError(f"{flow} 需要 {'/'.join(DEFAULTS[flow])}")
            else:
                choices = tuple(profiles)
        if flow in ("session", "stability"):
            if len(choices) < 2:
                if flow in names:
                    raise ValueError("会话切换至少需要两种配置")
                continue
            tasks.append(Task(flow, choices))
            continue
        for profile in choices:
            big = large or platform == "gentoo"
            if flow == "attention":
                tasks.extend(Task(flow, (profile,), variant=b) for b in ("native", "flash"))
            elif flow == "recover":
                tasks.extend(Task(flow, (profile,), variant=s) for s in ("sample", "decode"))
            elif flow == "decode" and big:
                tasks.append(Task(flow, (profile,), 1024, 2))
            elif flow == "benchmark" and big:
                tasks.append(Task(flow, (profile,), 768, 8))
            else:
                tasks.append(Task(flow, (profile,)))
    return tasks
