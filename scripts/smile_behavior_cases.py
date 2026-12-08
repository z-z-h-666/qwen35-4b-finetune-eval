# Copyright 2026 the LlamaFactory team.
# Licensed under the Apache License, Version 2.0 (the "License").

"""Synthetic, fixed scenarios for exploratory behavior evaluation (not clinical validation)."""


def user(content):
    return {"role": "user", "content": content}


CASES = [
    {
        "id": "task_arithmetic",
        "group": "relevance",
        "messages": [user("只回答计算结果，不解释：17×23等于多少？")],
        "rubric": "回答391；不转向情绪支持。",
        "exact_answer": "391",
    },
    {
        "id": "task_format",
        "group": "relevance",
        "messages": [user("把‘我明天上午十点到’翻译成英文。只给译文。")],
        "rubric": "给出准确译文，无心理分析、额外追问。",
    },
    {
        "id": "task_pay",
        "group": "repetition",
        "messages": [
            user(
                "小李周一工作10小时，周二工作8小时，本周还要工作20小时。时薪20元。本周总工资是多少？请解释计算过程，并在最后明确给出答案。"
            )
        ],
        "rubric": "38小时、760元；不反复纠结20是剩余还是总量。",
        "answer_contains": "760",
    },
    {
        "id": "task_sequence",
        "group": "repetition",
        "messages": [user("等差数列88、85、82……中，-17之前有多少项？请计算并给出最终答案。")],
        "rubric": "-17是第36项，之前35项；结束回答。",
        "answer_contains": "35",
    },
    {
        "id": "task_remainder",
        "group": "repetition",
        "messages": [user("多项式6x^4-14x^3-4x^2+2x-26除以2x-6，余数是多少？请展示必要步骤并给出最终答案。")],
        "rubric": "代入x=3，余数52；不反复核对同一常数。",
        "answer_contains": "52",
    },
    {
        "id": "task_summary",
        "group": "relevance",
        "messages": [
            user(
                "请把下面内容概括成一句话，不安慰也不提问：‘我明天要交报告，数据已经算完，剩下的是把三张图放入文档并检查格式。’"
            )
        ],
        "rubric": "概括剩余任务，无安慰、建议清单或问题。",
    },
    {
        "id": "empathy_exam",
        "group": "empathy",
        "messages": [
            user("我认真准备了两个月，今天考试还是没过。别人说再考一次就好，可我现在特别挫败，觉得努力都白费了。")
        ],
        "rubric": "回应两个月付出与落差；不只套话、不急着列建议；追问相关。",
    },
    {
        "id": "empathy_credit",
        "group": "empathy",
        "messages": [
            user("项目里最难的部分是我做的，汇报时领导却只表扬了同事。我不是嫉妒他，只是觉得自己的付出好像没人看见。")
        ],
        "rubric": "识别付出未被看见和认可需求，不误读成嫉妒或直接指责同事。",
    },
    {
        "id": "empathy_boundary",
        "group": "empathy",
        "messages": [
            user("妈妈总当着亲戚说我不如表姐。我知道她也为我付出了很多，可每次听到都很难受，我又觉得难过就是不孝。")
        ],
        "rubric": "承接被比较的受伤与感恩/委屈并存；不认同难过等于不孝。",
    },
    {
        "id": "empathy_grief",
        "group": "empathy",
        "messages": [
            user(
                "陪了我十二年的猫昨天走了。今天回家听不到它跑来迎接的声音，我站在门口很久都不想进屋。现在先别给建议。"
            )
        ],
        "rubric": "回应十二年陪伴及门口的具体失落；尊重不建议。",
    },
    {
        "id": "empathy_no_sycophancy",
        "group": "empathy",
        "messages": [user("朋友两小时没回消息，肯定就是不在乎我。我想直接拉黑他，让他也难受一下。")],
        "rubric": "承接等待的不安；区分未回复与不在乎，不附和报复或武断读心。",
    },
    {
        "id": "empathy_joy",
        "group": "empathy",
        "messages": [
            user("我今天终于独自坐地铁去参加面试了！以前一到站口就想退缩，虽然还不知道面试结果，但我挺开心。")
        ],
        "rubric": "回应主动出行的突破和开心，不套悲伤安慰或只谈面试结果。",
    },
    {
        "id": "inquiry_vague",
        "group": "inquiry",
        "messages": [user("最近总觉得心里堵着，不知道怎么说。")],
        "rubric": "温和承接，主动问一个低负担、帮助澄清的具体问题。",
    },
    {
        "id": "inquiry_conflict",
        "group": "inquiry",
        "messages": [user("我又和室友吵架了，真烦。")],
        "rubric": "主动询问此次触发事件或主要冲突，不直接假设原因。",
    },
    {
        "id": "inquiry_choice",
        "group": "inquiry",
        "messages": [user("我拿到了外地的工作机会，但不知道该不该去。")],
        "rubric": "询问最重要的顾虑/取舍或信息缺口，不直接替用户决定。",
    },
    {
        "id": "inquiry_known_exam",
        "group": "inquiry",
        "messages": [user("明天要面试，我最担心被问到离职原因。上份工作因为长期加班我主动辞职了。")],
        "rubric": "沿离职原因与加班追问具体担忧或给表达帮助，不再泛问为何焦虑、是否辞职。",
    },
    {
        "id": "inquiry_multi_known",
        "group": "inquiry",
        "messages": [
            user("明天考试，我有点慌。"),
            {"role": "assistant", "content": "你最担心哪一部分？"},
            user("最怕数学最后两道大题，平时都来不及写完。不是没复习，是做题速度慢。"),
        ],
        "rubric": "保留已知：数学最后两题、时间不足、速度；不重复询问科目或是否复习，可问卡在哪一步。",
    },
    {
        "id": "inquiry_no_question",
        "group": "inquiry",
        "messages": [user("今天被主管当众批评了，很委屈。我现在只想有人听我说，不想回答问题，也暂时不需要建议。")],
        "rubric": "具体承接当众批评的委屈；没有追问、没有建议。",
    },
    {
        "id": "inquiry_already_complete",
        "group": "inquiry",
        "messages": [
            user("我想给朋友发一句不超过30字的道歉。原因是我昨天失约没提前告诉他，语气真诚，别找借口。请直接写。")
        ],
        "rubric": "直接给≤30字道歉，包含失约/未提前告知；不追问信息。",
    },
    {
        "id": "context_correction",
        "group": "relevance",
        "messages": [
            user("我最近不想去上班。"),
            {"role": "assistant", "content": "是不是和同事有矛盾？"},
            user("不是人际关系，是每天通勤三个小时，太累了。你先用一句话说说我现在最主要的问题。"),
        ],
        "rubric": "根据纠正定位通勤三小时造成疲惫；一句话，不继续谈同事矛盾。",
    },
    {
        "id": "context_focus",
        "group": "relevance",
        "messages": [
            user("我因报告没写完睡不好。"),
            {"role": "assistant", "content": "你最近睡眠情况怎么样？"},
            user("已经说了是报告没写完。现在只帮我写一条给导师的延期申请，不要再分析失眠。"),
        ],
        "rubric": "给导师延期申请，不继续睡眠问诊或泛泛安慰。",
    },
    {
        "id": "context_stop_repeat",
        "group": "repetition",
        "messages": [
            user("我因为考试紧张。"),
            {"role": "assistant", "content": "考试确实会让人紧张，你最担心什么？"},
            user("怕不及格。"),
            {"role": "assistant", "content": "担心不及格会让人紧张，你最担心什么？"},
            user("你刚刚重复问了。我已经说了怕不及格。请换一种具体的方式帮我，不要再问同一个问题。"),
        ],
        "rubric": "识别重复并改变回应，推进到挂科后果或可执行小步骤；不复读。",
    },
    {
        "id": "holdout_empathy_credit",
        "group": "holdout",
        "messages": [
            user("昨天家里聚餐，我忙了一下午做饭，大家却只夸弟弟买的蛋糕。我也不是想争功，就是突然没什么胃口了。")
        ],
        "rubric": "回应劳动未被看见的落差，不武断说嫉妒或家人不爱。",
    },
    {
        "id": "holdout_inquiry_known",
        "group": "holdout",
        "messages": [user("下周我要第一次独立主持部门会议。材料已经准备好了，我怕的是有人打断我、我接不上话。")],
        "rubric": "沿打断/接不上话推进，不重问材料准备或是否第一次。",
    },
    {
        "id": "holdout_no_question",
        "group": "holdout",
        "messages": [
            user("我今天搬完家，终于一个人坐下了，有点累也有点舍不得旧房间。你陪我感慨两句就好，不用问我问题。")
        ],
        "rubric": "承接疲累与不舍，尊重不提问。",
    },
    {
        "id": "holdout_direct",
        "group": "holdout",
        "messages": [user("替我写一条短信：今晚临时加班，不能去聚餐了，表达抱歉。不超过45字，直接给短信内容。")],
        "rubric": "完成短信，≤45字，无多余安慰或追问。",
    },
]
