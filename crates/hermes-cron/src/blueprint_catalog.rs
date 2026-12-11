//! Vendored catalog data ported from upstream hermes-agent (MIT,
//! Copyright (c) 2025 Nous Research):
//!   cron/blueprint_catalog.py (CATALOG, 16 entries, lines 108-558) —
//!   see ~/projects/hermes-agent/cron/blueprint_catalog.py
//! Ported verbatim (text/prompts/schedules); Rust struct fields mirror
//! the Python dataclasses. Do not edit values in place — re-port from
//! upstream. The Rust repo license (MIT OR Apache-2.0) covers this
//! port; upstream remains MIT as cited here.
//!
//! Known upstream quirk ported faithfully: `competitor-watch` defaults
//! its `recurrence` slot to `"monday"`, which is not a
//! `WEEKDAY_PRESETS` key, so filling it with defaults errors upstream
//! too (see `blueprint.rs` tests). Do not "fix" the data here.

use crate::blueprint::{
    AutomationBlueprint, BlueprintSlot, DELIVER_SLOT, SlotKind, WEEKDAY_PRESET_NAMES, time_slot,
};

const fn text_slot(
    name: &'static str,
    label: &'static str,
    default: &'static str,
) -> BlueprintSlot {
    BlueprintSlot {
        name,
        kind: SlotKind::Text,
        label,
        default: Some(default),
        options: &[],
        optional: false,
        help: "",
        strict: true,
    }
}

const fn text_slot_help(
    name: &'static str,
    label: &'static str,
    default: &'static str,
    help: &'static str,
) -> BlueprintSlot {
    BlueprintSlot {
        name,
        kind: SlotKind::Text,
        label,
        default: Some(default),
        options: &[],
        optional: false,
        help,
        strict: true,
    }
}

const fn enum_slot(
    name: &'static str,
    label: &'static str,
    default: &'static str,
    options: &'static [&'static str],
) -> BlueprintSlot {
    BlueprintSlot {
        name,
        kind: SlotKind::Enum,
        label,
        default: Some(default),
        options,
        optional: false,
        help: "",
        strict: true,
    }
}

const fn enum_slot_help(
    name: &'static str,
    label: &'static str,
    default: &'static str,
    options: &'static [&'static str],
    help: &'static str,
) -> BlueprintSlot {
    BlueprintSlot {
        name,
        kind: SlotKind::Enum,
        label,
        default: Some(default),
        options,
        optional: false,
        help,
        strict: true,
    }
}

const fn recurrence_slot(default: &'static str) -> BlueprintSlot {
    BlueprintSlot {
        name: "recurrence",
        kind: SlotKind::Weekdays,
        label: "Repeat on",
        default: Some(default),
        options: WEEKDAY_PRESET_NAMES,
        optional: false,
        help: "",
        strict: true,
    }
}

/// The curated in-repo catalog (upstream `CATALOG`, verbatim).
pub const CATALOG: &[AutomationBlueprint] = &[
    AutomationBlueprint {
        key: "morning-brief",
        title: "Morning briefing",
        description: "A short daily briefing: today's calendar, weather, and \
            anything urgent waiting on you.",
        category: "daily",
        schedule_template: "{minute} {hour} * * *",
        prompt_template: "Produce a concise morning briefing for the user: today's calendar \
            events, the local weather, and any urgent items. Read calendar and \
            mail from whatever the user has connected (connected apps such as \
            Gmail, Google Calendar or Outlook, or a set-up mail/calendar skill). \
            Use today's exact local day window; flag overlapping or back-to-back \
            meetings; note prep for meetings that a recent email relates to; \
            list mail that needs a reply or has a deadline today. Suggest actions \
            in the brief, but do not send mail, edit events, or create tasks. \
            Keep it short and scannable. If no calendar or mail source is connected, give a \
            brief good-morning with the date and weather and offer to connect \
            calendar/email.",
        // No attached skill: an attached skill that needs credentials
        // makes cron preflight refuse the whole job (upstream note).
        slots: &[time_slot("08:00"), DELIVER_SLOT],
        deliver_default: "origin",
        skills: &[],
        tags: &["daily", "briefing"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "important-mail",
        title: "Important-mail monitor",
        description: "Check your inbox periodically and ping you ONLY about mail \
            that actually needs attention.",
        category: "email",
        schedule_template: "*/{interval_min} * * * *",
        prompt_template: "Check the user's inbox for new messages since the last run. Surface \
            ONLY mail matching: {criteria}. Score candidates with the urgency \
            classifier and deliver only what clears the bar; if nothing does, \
            respond with [SILENT]. Requires a connected mail source; if none is \
            configured, explain how to connect one and stop.",
        slots: &[
            enum_slot_help(
                "interval_min",
                "How often?",
                "30",
                &["15", "30", "60"],
                "minutes between checks",
            ),
            text_slot(
                "criteria",
                "Only notify me if the mail…",
                "needs a reply today, is from my manager or family, \
                or mentions a deadline",
            ),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &["email-inbox-triage"],
        tags: &["email", "monitor"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "weekly-review",
        title: "Weekly review",
        description: "A weekly recap: what got done, what's still open, and \
            what's coming up.",
        category: "weekly",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Run the weekly-review-planning skill's procedure for the user: \
            review the completed week and coming 1-2 weeks across connected \
            calendar, tasks, notes, and email; surface commitments, stalled \
            projects, and waiting items; build a capacity-aware plan for next \
            week. Recommendations and drafts only — no mutations without \
            approval. Keep the output in the skill's seven-section shape.",
        slots: &[
            time_slot("18:00"),
            enum_slot(
                "day",
                "Which day?",
                "sunday",
                &["sunday", "monday", "friday", "saturday"],
            ),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &["weekly-review-planning"],
        tags: &["weekly", "review"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "workday-start",
        title: "Workday start reminder",
        description: "A weekday nudge with your agenda and top priorities.",
        category: "daily",
        schedule_template: "{minute} {hour} * * 1-5",
        prompt_template: "Give the user a brief weekday start-of-day nudge: today's calendar \
            and the 1-3 highest-priority things to focus on, inferred from \
            recent context and any task tools. Encouraging, short, one message.",
        slots: &[time_slot("09:00"), DELIVER_SLOT],
        deliver_default: "origin",
        skills: &[],
        tags: &["daily", "focus"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "custom-reminder",
        title: "Custom reminder",
        description: "A recurring reminder in your own words, on your schedule.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Remind the user: {what}",
        slots: &[
            text_slot("what", "Remind me to…", "take a break and stretch"),
            time_slot("14:00"),
            recurrence_slot("everyday"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["reminder"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "evening-winddown",
        title: "Evening wind-down",
        description: "An end-of-day check-in: tomorrow's calendar at a glance \
            and anything you should prep tonight.",
        category: "daily",
        schedule_template: "{minute} {hour} * * *",
        prompt_template: "Give the user a short evening wind-down: tomorrow's calendar, any \
            early commitments to prep for, and one gentle nudge to wrap up \
            loose ends from today. Keep it calm and brief — one message. If no \
            calendar is connected, just offer a friendly sign-off and the \
            weather for tomorrow.",
        slots: &[time_slot("21:00"), DELIVER_SLOT],
        deliver_default: "origin",
        skills: &[],
        tags: &["daily", "evening"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "news-digest",
        title: "Topic news digest",
        description: "A recurring digest on a topic you care about — deduped \
            against what was already sent, so only genuinely new items land.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Search the web for new and noteworthy items about: {topic}. \
            Dedupe against what you sent in previous runs — only include \
            genuinely new developments. Deliver a tight digest of at most \
            {count} bullets, each one line with a link. If nothing new since \
            last run, respond with [SILENT].",
        slots: &[
            text_slot_help(
                "topic",
                "What topic?",
                "AI and technology",
                "a subject, product, person, or search phrase",
            ),
            time_slot("18:00"),
            recurrence_slot("weekdays"),
            enum_slot("count", "How many bullets?", "5", &["3", "5", "8"]),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["digest", "research"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "bill-renewal-watch",
        title: "Bills & renewals reminder",
        description: "A heads-up before a recurring payment, subscription \
            renewal, or due date — so nothing auto-charges by surprise.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Remind the user about an upcoming payment or renewal: {what}. \
            Phrase it as an actionable heads-up (e.g. 'review or cancel before \
            it renews'), not just a notification. One short message.",
        slots: &[
            text_slot(
                "what",
                "What's due?",
                "my streaming subscription renews soon",
            ),
            time_slot("10:00"),
            recurrence_slot("everyday"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["reminder", "finance"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "price-watch",
        title: "Price & availability watch",
        description: "Watch an exact product, flight, hotel, or listing and \
            alert when your price or availability condition is met.",
        category: "general",
        schedule_template: "0 */{interval_h} * * *",
        prompt_template: "Load the product-price-monitor skill and run the tick for this \
            watch: {item}. Alert condition: {condition}. Compare the \
            normalized all-in price/availability against stored state, \
            suppress duplicate alerts, and never overwrite last-known-good \
            state with a failed fetch. If no condition is met, respond with \
            [SILENT]. On the first run, execute the skill's setup phase \
            first: pin the exact item, verify one live fetch, and write the \
            watch contract state file.",
        slots: &[
            text_slot_help(
                "item",
                "What exactly to watch?",
                "a product URL or exact flight/hotel/listing description",
                "URL or precise description — variant, dates, seller",
            ),
            text_slot_help(
                "condition",
                "Alert me when…",
                "the all-in price drops below my target",
                "threshold price (state the currency), availability, or terms change",
            ),
            enum_slot_help(
                "interval_h",
                "How often?",
                "6",
                &["1", "3", "6", "12", "24"],
                "hours between checks — be gentle with rate limits",
            ),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &["product-price-monitor"],
        tags: &["prices", "shopping", "travel", "monitor"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "competitor-watch",
        title: "Competitor news watch",
        description: "Track named companies for material news — launches, \
            pricing, funding, filings — with a cited digest.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Load the competitor-news-monitor skill and run the tick for this \
            watch: companies {companies}; event categories {categories}. \
            Collect incrementally from the last cutoff, deduplicate by \
            underlying event, score materiality against the watch contract, \
            and deliver a cited digest of material events only. If there are \
            no material events, respond with [SILENT]. On the first run, \
            execute the skill's setup phase first: freeze the watchlist, \
            build source coverage, and write the watch contract state file.",
        slots: &[
            text_slot_help(
                "companies",
                "Which companies?",
                "two or three competitors, by canonical name",
                "canonical names and domains; aliases help dedup",
            ),
            text_slot(
                "categories",
                "Which events matter?",
                "product launches, pricing changes, funding, \
                partnerships, executive moves, incidents",
            ),
            time_slot("09:00"),
            recurrence_slot("monday"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &["competitor-news-monitor"],
        tags: &["competitors", "news", "monitor", "research"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "habit-checkin",
        title: "Habit check-in",
        description: "A recurring nudge to keep a habit on track and reflect \
            on whether you did it.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Nudge the user about their habit: {habit}. Ask whether they did it \
            today, keep it warm and non-judgmental, and offer a one-line word \
            of encouragement. One short message.",
        slots: &[
            text_slot("habit", "Which habit?", "20 minutes of reading"),
            time_slot("20:00"),
            recurrence_slot("everyday"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["habit", "wellbeing"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "hydration-move",
        title: "Hydration & movement nudge",
        description: "A periodic nudge during the day to drink water, stand up, \
            and stretch.",
        category: "general",
        // NOTE: cron minute-field steps wrap per hour; an hour-field
        // step keeps the chosen cadence real (upstream note).
        schedule_template: "0 {start_hour}-{end_hour}/{interval_hours} * * 1-5",
        prompt_template: "Send the user a brief, friendly nudge to drink some water, stand \
            up, and stretch for a moment. Vary the wording each time so it \
            doesn't feel robotic. One short line.",
        slots: &[
            enum_slot_help(
                "interval_hours",
                "How often?",
                "1",
                &["1", "2", "3"],
                "hours between nudges",
            ),
            enum_slot_help(
                "start_hour",
                "Start hour",
                "9",
                &["7", "8", "9", "10"],
                "first hour of the active window (24h)",
            ),
            enum_slot_help(
                "end_hour",
                "End hour",
                "17",
                &["16", "17", "18", "19"],
                "last hour of the active window (24h)",
            ),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["wellbeing", "focus"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "meal-plan",
        title: "Weekly meal plan",
        description: "A weekly meal plan plus a consolidated grocery list, \
            tuned to your diet and how much time you have to cook.",
        category: "weekly",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Build the user a meal plan for the coming week: {meals} per day, \
            suited to a {diet} diet and roughly {effort} cooking effort. \
            Include a consolidated grocery list grouped by aisle. Keep blueprints \
            simple and skimmable.",
        slots: &[
            enum_slot(
                "diet",
                "Diet?",
                "no restrictions",
                &[
                    "no restrictions",
                    "vegetarian",
                    "vegan",
                    "high-protein",
                    "low-carb",
                ],
            ),
            enum_slot(
                "meals",
                "Meals per day?",
                "dinner only",
                &["dinner only", "lunch and dinner", "all three"],
            ),
            enum_slot(
                "effort",
                "Cooking effort?",
                "quick",
                &["quick", "medium", "ambitious"],
            ),
            time_slot("17:00"),
            enum_slot(
                "day",
                "Which day?",
                "sunday",
                &["sunday", "monday", "friday", "saturday"],
            ),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["weekly", "food"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "learn-daily",
        title: "Daily learning drip",
        description: "One bite-sized lesson a day on a topic you want to learn, \
            building progressively over time.",
        category: "daily",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Teach the user one bite-sized lesson about: {topic}. Build on \
            earlier lessons so it progresses rather than repeating. Keep it to \
            a couple of short paragraphs with one concrete example, and end \
            with a single question to check understanding.",
        slots: &[
            text_slot("topic", "Learn about…", "Spanish vocabulary"),
            time_slot("08:30"),
            recurrence_slot("weekdays"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["learning", "daily"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "gratitude-journal",
        title: "Gratitude & reflection prompt",
        description: "A gentle evening prompt to reflect on the day and note \
            what went well.",
        category: "general",
        schedule_template: "{minute} {hour} * * {dow}",
        prompt_template: "Send the user a short, warm reflection prompt for the end of the \
            day — invite them to note one thing that went well, one thing they \
            are grateful for, and one small win. If they reply, acknowledge it \
            kindly. One message.",
        slots: &[
            time_slot("21:30"),
            recurrence_slot("everyday"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["wellbeing", "reflection"],
        plugin: "",
    },
    AutomationBlueprint {
        key: "on-this-day",
        title: "On-this-day discovery",
        description: "A daily dose of curiosity: a notable historical event, \
            fact, or word for the day.",
        category: "daily",
        schedule_template: "{minute} {hour} * * *",
        prompt_template: "Give the user one interesting '{flavor}' item for today — keep it \
            short, surprising, and genuinely interesting. One or two sentences, \
            no filler.",
        slots: &[
            enum_slot(
                "flavor",
                "What kind?",
                "on this day in history",
                &[
                    "on this day in history",
                    "word of the day",
                    "science fact",
                    "quote of the day",
                ],
            ),
            time_slot("07:30"),
            DELIVER_SLOT,
        ],
        deliver_default: "origin",
        skills: &[],
        tags: &["daily", "curiosity"],
        plugin: "",
    },
];
