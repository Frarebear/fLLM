//! The first-start engine page of the app (`view` of `firststart.rs`):
//! welcome, the card that was found, the recommended engine with its size
//! and reason, the others behind *More engines*, the download with progress
//! and pause, the offline states, and the file choice. Every word comes
//! from `firststart_strings` (one function per string).

use crate::app::Message;
use crate::firststart::{FsState, FirstStart};
use crate::theme::{self, Tokens};
use iced::widget::{button, column, container, progress_bar, row, text, text_input, Space};
use iced::{Element, Font, Length};

fn fs_msg(e: crate::firststart::FsEvent) -> Message {
    Message::Fs(e)
}

fn small<'a>(t: Tokens, s: impl Into<String>) -> Element<'a, Message> {
    text(s.into()).size(12).color(t.muted).into()
}

fn primary<'a>(t: Tokens, label: String, msg: Message) -> Element<'a, Message> {
    button(text(label).size(13)).on_press(msg).padding([6, 14]).style(theme::primary_button(t)).into()
}

fn secondary<'a>(t: Tokens, label: String, msg: Message) -> Element<'a, Message> {
    button(text(label).size(12)).on_press(msg).padding([5, 12]).style(theme::secondary_button(t)).into()
}

fn ghost<'a>(t: Tokens, label: String, msg: Message) -> Element<'a, Message> {
    button(text(label).size(12)).on_press(msg).padding([5, 12]).style(theme::ghost_button(t)).into()
}

/// The card line and the reason line of the offer.
fn card_lines<'a>(t: Tokens, fs: &'a FirstStart) -> Element<'a, Message> {
    let mut col = column![].spacing(6);
    if let Some(card) = fs.first_card() {
        let mut line = format!("{} ({})", card.name, match card.kind {
            crate::gpudetect::CardKind::Nvidia => "NVIDIA",
            crate::gpudetect::CardKind::Amd => "AMD",
            crate::gpudetect::CardKind::Intel => "Intel",
            _ => "graphics",
        });
        if !card.driver_text.is_empty() {
            line.push_str(", ");
            line.push_str(&crate::i18n::tr("Driver: {0}", &[card.driver_text.as_str().to_owned()]));
        } else if let Some(d) = card.driver {
            line.push_str(", ");
            line.push_str(&crate::i18n::tr("Driver: {0}.{1}.{2}", &[d.0.to_string(), d.1.to_string(), d.2.to_string()]));
        }
        col = col.push(text(crate::firststart_strings::found_card_label()).size(13).color(t.fg_soft));
        col = col.push(text(line).size(14).color(t.fg).font(Font { weight: iced::font::Weight::Semibold, ..crate::app::UI_FONT }));
        if let Some(m) = &fs.machine {
            let real = m.cards.iter().filter(|c| c.kind != crate::gpudetect::CardKind::None).count();
            if real > 1 {
                col = col.push(small(t, crate::firststart_strings::multi_card_note(real)));
            }
        }
    } else {
        col = col.push(text(crate::firststart_strings::no_card()).size(13).color(t.fg_soft));
    }
    if let Some(o) = &fs.offer {
        if let Some(reason) = crate::firststart::reason_line(&o.decision) {
            col = col.push(small(t, reason));
        }
    }
    col.into()
}

fn downloads_line(fs: &FirstStart) -> (f64, f64, u64) {
    if let FsState::Downloading { written, total, .. } = fs.state {
        let pct = written.checked_mul(100).and_then(|w| w.checked_div(total)).unwrap_or(0);
        (written as f64 / 1_000_000.0, total as f64 / 1_000_000.0, pct)
    } else {
        (0.0, 0.0, 0)
    }
}

/// The page itself, drawn as a layer over the window while `fs_open`.
pub fn view<'a>(t: Tokens, fs: &'a FirstStart, engine_starting: bool) -> Element<'a, Message> {
    use crate::firststart::FsEvent as E;
    let mut body = column![text(crate::firststart_strings::welcome_title()).size(24).color(t.fg)].spacing(6);
    let mut actions = row![].spacing(8);
    match &fs.state {
        FsState::Looking => {
            body = body.push(text(crate::firststart_strings::looking()).size(13).color(t.fg_soft));
            actions = actions.push(secondary(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::Offer => {
            body = body.push(card_lines(t, fs));
            if let Some(o) = &fs.offer {
                if let Some(plan) = &o.plan {
                    body = body.push(text(if fs.first_card().is_some() { crate::firststart_strings::needs_download() } else { crate::firststart_strings::needs_download_no_card() }).size(13).color(t.fg_soft));
                    body = body.push(text(format!("{}: {}: {}", crate::firststart_strings::recommended_title(), crate::firststart_strings::engine_name(o.decision.recommended), crate::firststart_strings::engine_offer(plan.size as f64 / 1_000_000.0))).size(14).color(t.fg));
                    body = body.push(small(t, crate::firststart_strings::checked_note()));
                    if fs.fits() == Some(false) {
                        if let Some(free) = o.free_bytes {
                            body = body.push(text(crate::firststart_strings::no_space(plan.size as f64 * 2.0 / 1_000_000.0, free as f64 / 1_000_000.0)).size(12).color(t.fg_soft));
                        }
                    }
                    let download_ok = fs.fits() != Some(false);
                    let btn: Element<'a, Message> = if download_ok {
                        primary(t, crate::firststart_strings::download_engine(), fs_msg(E::Download(o.decision.recommended)))
                    } else {
                        secondary(t, crate::firststart_strings::check_again(), fs_msg(E::Retry))
                    };
                    actions = actions.push(btn);
                } else {
                    body = body.push(text(crate::firststart_strings::no_release_body()).size(13).color(t.fg_soft));
                }
                // the others behind More engines
                let more_label = if fs.show_more { crate::firststart_strings::fewer_engines() } else { crate::firststart_strings::more_engines() };
                actions = actions.push(ghost(t, more_label, fs_msg(E::ToggleMore)));
                if fs.show_more {
                    body = body.push(text(crate::firststart_strings::other_engines()).size(13).color(t.fg_soft));
                    for offer in &o.decision.offers {
                        if offer.variant == o.decision.recommended {
                            continue;
                        }
                        let plan_line = o.other_plans.iter().find(|(v, _)| *v == offer.variant).map(|(_, p)| crate::firststart_strings::engine_offer(p.size as f64 / 1_000_000.0)).unwrap_or_default();
                        let mut row_line = format!("{}: {}", crate::firststart_strings::engine_name(offer.variant), plan_line);
                        if !offer.can_start {
                            row_line.push_str(&format!(" ({})", crate::firststart_strings::cannot_start_reason(offer.variant, &offer.reason)));
                        }
                        body = body.push(row![text(row_line).size(12).color(t.muted).width(Length::Fill), if offer.can_start && o.other_plans.iter().any(|(v, _)| *v == offer.variant) { secondary(t, crate::firststart_strings::download(), fs_msg(E::Download(offer.variant))) } else { Space::new().width(60).into() }].spacing(8));
                    }
                }
            }
            actions = actions.push(ghost(t, crate::firststart_strings::have_file(), fs_msg(E::HaveFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::Offline { detail } => {
            body = body.push(card_lines(t, fs));
            body = body.push(text(crate::firststart_strings::offline_body()).size(13).color(t.fg_soft));
            body = body.push(details(t, detail));
            actions = actions.push(primary(t, crate::firststart_strings::try_again(), fs_msg(E::Retry)));
            actions = actions.push(ghost(t, crate::firststart_strings::have_file(), fs_msg(E::HaveFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::Error { detail } => {
            body = body.push(card_lines(t, fs));
            body = body.push(text(crate::firststart_strings::error_body()).size(13).color(t.fg_soft));
            body = body.push(details(t, detail));
            actions = actions.push(primary(t, crate::firststart_strings::try_again(), fs_msg(E::Retry)));
            actions = actions.push(ghost(t, crate::firststart_strings::have_file(), fs_msg(E::HaveFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::NoRelease => {
            body = body.push(card_lines(t, fs));
            body = body.push(text(crate::firststart_strings::no_release_body()).size(13).color(t.fg_soft));
            actions = actions.push(primary(t, crate::firststart_strings::try_again(), fs_msg(E::Retry)));
            actions = actions.push(ghost(t, crate::firststart_strings::have_file(), fs_msg(E::HaveFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::Downloading { paused, .. } => {
            let (wmb, tmb, pct) = downloads_line(fs);
            body = body.push(text(crate::firststart_strings::downloading()).size(16).color(t.fg));
            body = body.push(text(crate::firststart_strings::progress_line(wmb, tmb, pct)).size(13).color(t.fg_soft));
            body = body.push(progress_bar(0.0..=100.0, pct as f32).style(theme::download_bar(t)));
            if *paused {
                body = body.push(small(t, crate::firststart_strings::paused_line()));
                actions = actions.push(primary(t, crate::firststart_strings::resume(), fs_msg(E::Resume)));
            } else {
                actions = actions.push(secondary(t, crate::firststart_strings::pause(), fs_msg(E::Pause)));
            }
            actions = actions.push(ghost(t, crate::firststart_strings::cancel_download(), fs_msg(E::CancelDownload)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::Verifying => {
            body = body.push(text(crate::firststart_strings::verifying()).size(13).color(t.fg_soft));
        }
        FsState::Unpacking => {
            body = body.push(text(crate::firststart_strings::unpacking()).size(13).color(t.fg_soft));
        }
        FsState::Testing => {
            body = body.push(text(crate::firststart_strings::testing()).size(13).color(t.fg_soft));
        }
        FsState::Installing => {
            body = body.push(text(crate::firststart_strings::installing()).size(13).color(t.fg_soft));
        }
        FsState::FileChoice => {
            body = body.push(card_lines(t, fs));
            body = body.push(text(crate::firststart_strings::file_title()).size(16).color(t.fg));
            body = body.push(small(t, crate::firststart_strings::file_hint()));
            body = body.push(text(crate::firststart_strings::file_path_label()).size(12).color(t.muted));
            body = body.push(text_input("", &fs.file_path).on_input(|p| fs_msg(E::FilePath(p))).padding([5, 10]).width(Length::Fill));
            body = body.push(button(text(crate::firststart_strings::choose_file()).size(12)).on_press(Message::FsChooseFile).padding([5, 12]).style(theme::secondary_button(t)));
            if !fs.detail.is_empty() {
                body = body.push(text(fs.detail.as_str()).size(13).color(t.fg_soft));
            }
            body = body.push(text(crate::firststart_strings::pasted_sum_label()).size(12).color(t.muted));
            body = body.push(text_input("", &fs.file_sum).on_input(|p| fs_msg(E::FileSum(p))).padding([5, 10]).width(Length::Fill));
            actions = actions.push(primary(t, crate::firststart_strings::use_file(), fs_msg(E::UseFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::use_unchecked(), fs_msg(E::UseUncheckedFile)));
            actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
        }
        FsState::NothingNeeded => {}
        FsState::SwapPending { to_version, variant, .. } => {
            // its own page: the sentences that say what happened and, while
            // the started engine is on its way up, that it is starting; the
            // two buttons that decide it. Nothing else.
            body = body.push(text(crate::firststart_strings::swap_sentence(*variant, to_version)).size(13).color(t.fg_soft));
            body = body.push(text(crate::firststart_strings::swap_not_answered()).size(13).color(t.fg_soft));
            if engine_starting {
                body = body.push(small(t, crate::firststart_strings::engine_starting_line()));
            }
            actions = actions
                .push(primary(t, crate::firststart_strings::swap_keep(), fs_msg(crate::firststart::FsEvent::SwapKeep)))
                .push(ghost(t, crate::firststart_strings::swap_back(), fs_msg(crate::firststart::FsEvent::SwapBack)));
        }
        FsState::Ready => {
            body = body.push(text(crate::firststart_strings::ready_title()).size(16).color(t.fg));
            body = body.push(small(t, crate::firststart_strings::ready_line()));
            if let Some(o) = &fs.offer {
                body = body.push(small(t, crate::firststart_strings::current_engine(&format!("{} {}", crate::firststart_strings::engine_name(o.decision.recommended), o.release_tag.trim_start_matches('v')))));
            }
            actions = actions.push(primary(t, crate::firststart_strings::continue_app(), fs_msg(E::Continue)));
        }
        FsState::Failed { message, can_resume } => {
            body = body.push(card_lines(t, fs));
            body = body.push(text(message.as_str()).size(13).color(t.fg_soft));
            if *can_resume {
                actions = actions.push(primary(t, crate::firststart_strings::resume(), fs_msg(E::Resume)));
                actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
            } else {
                actions = actions.push(primary(t, crate::firststart_strings::try_again(), fs_msg(E::Retry)));
                actions = actions.push(ghost(t, crate::firststart_strings::have_file(), fs_msg(E::HaveFile)));
                actions = actions.push(ghost(t, crate::firststart_strings::continue_without(), fs_msg(E::ContinueWithout)));
            }
        }
    }
    let card = container(column![body.spacing(10), actions.spacing(8).wrap()].spacing(14).padding(24).width(560))
        .style(move |_| container::Style { background: Some(iced::Background::Color(t.surface)), border: iced::Border { width: 1.0, color: t.separator, radius: 12.0.into() }, ..Default::default() });
    // One layer for the whole page: the dim and the card are painted together
    // (the `opaque` wrapper keeps the touches of this layer inside it). Two
    // stacked layers (dim behind, card above) leave stepped blocks on the
    // software renderer: its damage repaint of a changed layer does not
    // re-read what stands behind it. The click beside the card still belongs
    // to the backdrop layer under this one.
    iced::widget::opaque(
        container(card)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(iced::alignment::Horizontal::Center)
            .align_y(iced::alignment::Vertical::Center)
            .style(move |_| container::Style { background: Some(iced::Background::Color(crate::app::backdrop_colour())), ..Default::default() }),
    )
    .into()
}

fn details<'a>(t: Tokens, detail: &str) -> Element<'a, Message> {
    if detail.is_empty() {
        return Space::new().height(1).into();
    }
    column![text(crate::firststart_strings::details()).size(12).color(t.muted), text(detail.to_string()).size(12).color(t.muted)].spacing(2).into()
}
