//! Settings > Runtime: how freely the app works — the turbo switch.
//! The card of `runtime.js` in the `spane-runtime` pane of `shell.html`, with the line
//! that file writes (`rtStatus`) and the question it asks before the turbo switch goes on.
//! before the turbo switch goes on.

use crate::app::Message;
use crate::models::{bold, card};
use crate::theme::{self, Tokens};
use iced::widget::{button, column, container, row, text, Space};
use iced::{Alignment, Element, Font, Length};

/// What `GET /api/studio/runtime` answers (`status()` of `studio_mode.rs`).
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
pub struct Status {
    #[serde(default)]
    pub turbo: bool,
}



/// What the settings page needs to draw the two cards. Every field is a borrow, so the view
/// is copied into each of the two cards.
#[derive(Clone, Copy)]
pub struct RuntimeView<'a> {
    /// `None` until `GET /api/studio/runtime` answered.
    pub status: Option<&'a Status>,
    /// The line of `rtStatus`: `Saved.` or what went wrong.
    pub say: &'a str,
}

/// The question a switch asks before it goes on (`confirmDialog` of `runtime.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confirm {
    Turbo,
}

impl Confirm {
    /// The sentence of the dialog.
    pub fn question(self) -> &'static str {
        match self {
            Confirm::Turbo => "Turbo removes every permission question. Continue?",
        }
    }

    /// The title of the dialog (the Studio's `confirmDialog` has no title of its own; the window
    /// asks with the sentence alone, like its other questions).
    pub fn title(self) -> &'static str {
        match self {
            Confirm::Turbo => "Turbo",
        }
    }
}

/// The two cards, in the order the Studio's pane draws them.
pub fn section<'a>(t: Tokens, v: RuntimeView<'a>) -> Element<'a, Message> {
    column![turbo_card(t, v)]
        .spacing(14)
        .into()
}

/// The card with a red ring and a red title (`border:1px solid var(--destructive)` of the two
/// cards that can do damage).
fn danger_card<'a>(t: Tokens, title: &'a str, body: Element<'a, Message>) -> Element<'a, Message> {
    container(column![text(title).size(13).font(bold()).color(t.danger), body].spacing(12))
        .padding(16)
        .width(Length::Fill)
        .style(move |_| iced::widget::container::Style {
            background: Some(iced::Background::Color(t.surface)),
            text_color: Some(t.fg),
            border: iced::Border { radius: theme::R_LG.into(), width: 1.0, color: t.danger },
            shadow: iced::Shadow { color: iced::Color { a: if t.dark { 0.35 } else { 0.08 }, ..iced::Color::BLACK }, offset: iced::Vector::new(0.0, 4.0), blur_radius: 18.0 },
            ..Default::default()
        })
        .into()
}

/// The switch of a checkbox (`rtTurbo`): On and Off, the selected one filled.
fn switch<'a>(t: Tokens, on: bool, enabled: bool, when_on: Message, when_off: Message) -> Element<'a, Message> {
    let mut r = row![].spacing(2);
    for (label, selected, message) in [("On", on, when_on), ("Off", !on, when_off)] {
        r = r.push(
            button(text(label).size(13).width(Length::Fill).align_x(Alignment::Center))
                .on_press_maybe(enabled.then_some(message))
                .width(70.0)
                .padding([5, 10])
                .style(move |_, status| {
                    let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
                    button::Style {
                        background: Some(iced::Background::Color(if selected {
                            t.primary_soft
                        } else if hovered && enabled {
                            t.fill_hover
                        } else {
                            iced::Color::TRANSPARENT
                        })),
                        text_color: if selected { t.primary } else if enabled { t.fg_soft } else { t.muted },
                        border: iced::border::rounded(8),
                        ..Default::default()
                    }
                }),
        );
    }
    container(r)
        .padding(2)
        .style(move |_| container::Style {
            background: Some(iced::Background::Color(t.fill)),
            border: iced::border::rounded(10),
            ..Default::default()
        })
        .into()
}


/// The description of the first card (the `<div class="app-item-desc">` of `runtime.js`, with


/// The description of the turbo card.
pub const TURBO_HELP: &str = "No permission questions at all: every tool call runs, and nothing stops to ask. Meant for a machine you trust and work you can throw away. Deny rules are ignored too, because that is what \u{201c}no restrictions\u{201d} means \u{2014} turn it off again when the job is done.";



fn turbo_card<'a>(t: Tokens, v: RuntimeView<'a>) -> Element<'a, Message> {
    let turbo = v.status.is_some_and(|d| d.turbo);
    let body = column![
        text(TURBO_HELP).size(13).color(t.fg_soft),
        row![
            text("Enable turbo").size(13).width(Length::Fill),
            switch(t, turbo, v.status.is_some(), Message::RuntimeTurbo(true), Message::RuntimeTurbo(false)),
        ]
        .spacing(10)
        .align_y(Alignment::Center),
        text(v.say).size(11).font(Font::MONOSPACE).color(if v.say.starts_with("Saved") { t.muted } else { t.danger }),
    ]
    .spacing(10);
    danger_card(t, "Turbo", body.into())
}

/// The question before turbo goes on (`confirmDialog` of `runtime.js`).
pub fn confirm_window<'a>(t: Tokens, kind: Confirm) -> Element<'a, Message> {
    let window = container(
        column![
            text(kind.title()).size(16).font(bold()),
            text(kind.question()).size(13).color(t.fg_soft),
            row![
                Space::new().width(Length::Fill),
                button(text("Cancel").size(13))
                    .on_press(Message::RuntimeConfirmCancel)
                    .padding([6, 12])
                    .style(theme::ghost_button(t)),
                button(text("OK").size(13))
                    .on_press(Message::RuntimeConfirmOk)
                    .padding([6, 12])
                    .style(theme::primary_button(t)),
            ],
        ]
        .spacing(10),
    )
    .padding(16)
    .width(460)
    .style(theme::card(t, theme::R_LG, false));
    container(iced::widget::opaque(window)).center_x(Length::Fill).center_y(Length::Fill).width(Length::Fill).height(Length::Fill).padding(24).into()
}


/// The notice when the turbo switch changes (`/turbo` of the Code page; the settings page says
/// the same when its switch is saved).
pub fn turbo_notice(on: bool) -> &'static str {
    if on {
        "Turbo is on: every tool call runs, nothing asks."
    } else {
        "Turbo is off: the usual permission questions are back."
    }
}


#[cfg(test)]
mod tests {
    use super::*;




}
