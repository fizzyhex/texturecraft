//! Side panels keep their last drawing while a stroke runs and nothing they show changes

use craft::ui::contract::{MemoProps, MemoView};
use egui::{Context, Event, Id, Modifiers, TouchPhase, Ui, UiBuilder};
use texturecraft_engine::core::LayerId;
use texturecraft_engine::session::StackTarget;

use crate::TextureCraftApp;
use crate::docking::{Jumped, Panel};

/// How long (seconds) a resting panel can go without being built: the bound on a change nothing announced
const LONGEST_REST: f64 = 0.25;

/// What tells the panels' content apart beyond the input and the requests that change it
#[derive(Clone, PartialEq)]
struct Shown {
    project: u64,
    mesh: u64,
    revision: u64,
    set: usize,
    layer: Option<LayerId>,
    target: StackTarget,
    modifiers: Modifiers,
    language: &'static str,
}

/// Whether the panels rest in this pass
#[derive(Default)]
pub(crate) struct PanelRest {
    /// A stroke runs and no job reports progress
    resting: bool,
    /// Moves whenever something a panel may show changed
    epoch: u64,
    now: f64,
    shown: Option<Shown>,
    /// The panels whose last run showed a histogram, which the frame has to see requested to keep it
    histogram: Option<Panel>,
    /// The panels built, in order
    #[cfg(test)]
    built: Vec<Panel>,
}

impl PanelRest {
    /// Every panel is built in the next pass
    pub(crate) fn wake(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }
}

/// Whether `panel` rests during a stroke: the panels beside the viewport while painting. The others (the logs, which a
/// stroke writes to, and those with a strip) are built in every pass.
fn rests(panel: Panel) -> bool {
    use Panel::*;
    matches!(panel, Assets | AssetsSecond | TextureSetList | Layers | TextureSetSettings | Properties | Tools)
}

/// Whether `event` only continues the stroke: the pointer or the pen moved
fn continues_stroke(event: &Event) -> bool {
    matches!(event, Event::PointerMoved(_) | Event::MouseMoved(_) | Event::Touch { phase: TouchPhase::Move, .. })
}

/// Decide for this pass whether the panels rest. Called at the end of `logic`, which runs before every pass.
pub(crate) fn follow(app: &mut TextureCraftApp, ctx: &Context) {
    let session = &app.session;
    let (now, modifiers, moved_only) = ctx.input(|input| (input.time, input.modifiers, input.raw.events.iter().all(continues_stroke)));
    let shown = Shown {
        project: session.project_id,
        mesh: session.mesh_id,
        revision: session.revision,
        set: session.ts(),
        layer: session.selected_layer(),
        target: session.target,
        modifiers,
        language: crate::i18n::current().code,
    };
    let working = app.bake.is_some() || !app.link_cooks.is_empty();
    #[cfg(not(target_arch = "wasm32"))]
    let working = working || app.save_job.is_some() || app.load_job.is_some() || app.high_poly_job.is_some();
    let resting = session.stroke_active() && !working;

    let rest = &mut app.panel_rest;
    if !moved_only || rest.shown.as_ref() != Some(&shown) || resting != rest.resting {
        rest.wake();
    }
    rest.shown = Some(shown);
    rest.resting = resting;
    rest.now = now;
}

/// What a resting panel's body reads
#[derive(MemoProps)]
struct Body<'a> {
    /// Moves with everything a panel may show ([`PanelRest::epoch`])
    epoch: u64,
    /// Moves once per [`LONGEST_REST`]
    turn: u64,
    #[memo_props(covered_by = "epoch", reason = "`follow` moves the epoch with the app state a panel shows, and a turn bounds the rest")]
    app: &'a mut TextureCraftApp,
    #[memo_props(hash = "a plain enum")]
    panel: Panel,
}

/// Show `panel`'s body, or its last drawing while it rests. The framework builds a resting panel again when the
/// pointer, the focus or a request reaches it, when its place, its theme or a layer over it changes, and while it
/// animates or waits for a picture.
pub(crate) fn body(app: &mut TextureCraftApp, ui: &mut Ui, panel: Panel, jumped: &Jumped) {
    if !rests(panel) {
        crate::docking::panel_body(app, ui, panel, jumped);
        return;
    }

    let rest = &app.panel_rest;
    if !rest.resting || rest.histogram == Some(panel) {
        // Not through the memoized view: keeping a record of every run would cost more than building the panel
        build(app, ui, panel);
        return;
    }

    // Each panel's turn ends at another time, so no frame builds them all
    let offset = panel as usize as f64 / Panel::ALL.len() as f64;
    let (epoch, turn) = (rest.epoch, (rest.now / LONGEST_REST + offset) as u64);
    let build_body = |body: &mut Body<'_>, ui: &mut Ui| build(body.app, ui, body.panel);
    let _ = MemoView::new("panel_body", Body { epoch, turn, app, panel }, build_body).shown_out_of_view().show(ui);
}

/// Build `panel`'s body. Its content has the panel's own id, so what its widgets keep (a scroll offset, an open section,
/// the focus) is the same whether it rests or not.
fn build(app: &mut TextureCraftApp, ui: &mut Ui, panel: Panel) {
    let shown_before = std::mem::take(&mut app.histograms.shown);
    let content = UiBuilder::new().scope_id(Id::unique(("panel_body", panel)));
    ui.scope_builder(content, |ui| crate::docking::panel_body(app, ui, panel, &Jumped::default()));

    let rest = &mut app.panel_rest;
    #[cfg(test)]
    rest.built.push(panel);
    if app.histograms.shown {
        rest.histogram = Some(panel);
    } else if rest.histogram == Some(panel) {
        rest.histogram = None;
    }
    app.histograms.shown |= shown_before;
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;
    use serde_json::json;
    use texturecraft_engine::Session;

    const STEP: f32 = 1.0 / 240.0;

    /// A ball with an empty paint layer and a stroke under way in the middle of the 3D view, settled
    fn painting() -> Harness<'static, TextureCraftApp> {
        let session = Session::new_project("Rest", texturecraft_engine::geom::primitives::sphere(1.0, 48, 24), "builtin:sphere", None, 128).unwrap();
        let builder = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(STEP);
        let mut harness = builder.with_context_setup(crate::framework::install_headless).build_eframe(|context| TextureCraftApp::new(context, session));
        harness.state_mut().run("layer.add.paint", json!({})).unwrap();
        harness.state_mut().ui.layout = crate::state::ViewLayout::Only3D;
        harness.run_steps(200);
        press(&mut harness);
        harness
    }

    fn press(harness: &mut Harness<'_, TextureCraftApp>) {
        let center = harness.state().viewport_rect.center();
        harness.drag_at(center);
        harness.run_steps(2);
        assert!(harness.state().session.stroke_active(), "the press paints");

        // Until the panels are at rest at the start of a turn
        for step in 0..400 {
            if built(harness, |h| h.hover_at(center + egui::vec2((step % 7) as f32, 0.0))).is_empty() && built(harness, |_| {}).is_empty() {
                return;
            }
        }
        panic!("the panels never rest");
    }

    /// The panels built in the frame after `act`
    fn built(harness: &mut Harness<'_, TextureCraftApp>, act: impl FnOnce(&mut Harness<'_, TextureCraftApp>)) -> Vec<Panel> {
        act(harness);
        harness.state_mut().panel_rest.built.clear();
        harness.run_steps(1);
        let mut built = harness.state_mut().panel_rest.built.clone();
        built.sort_unstable_by_key(|panel| *panel as usize);
        built.dedup();
        built
    }

    /// The side panels the painting layout shows
    const SHOWN: [Panel; 5] = [Panel::Assets, Panel::TextureSetList, Panel::Layers, Panel::Properties, Panel::Tools];

    fn all_shown(built: &[Panel]) -> bool {
        SHOWN.iter().all(|panel| built.contains(panel))
    }

    /// What `shape` draws under `clip`, shape by shape: a replay adds what a run drew as one chunk
    fn flatten(clip: egui::Rect, shape: &egui::Shape, out: &mut Vec<(egui::Rect, egui::Shape)>) {
        match shape {
            egui::Shape::Noop => {}
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| flatten(clip, shape, out)),
            egui::Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| flatten(shape.clip_rect, &shape.shape, out)),
            shape => out.push((clip, shape.clone())),
        }
    }

    /// What the last frame drew beside the viewport
    fn drawing(harness: &Harness<'_, TextureCraftApp>) -> Vec<(egui::Rect, egui::Shape)> {
        let view = harness.state().viewport_rect;
        let mut shapes = Vec::new();
        for shape in &harness.output().shapes {
            flatten(shape.clip_rect, &shape.shape, &mut shapes);
        }
        shapes.retain(|(clip, _)| !view.intersects(*clip));
        shapes
    }

    #[test]
    fn panels_rest_while_a_stroke_moves_and_draw_the_same() {
        let mut harness = painting();
        let center = harness.state().viewport_rect.center();

        let mut rested = 0;
        for step in 0..30 {
            let built = built(&mut harness, |h| h.hover_at(center + egui::vec2(step as f32, 4.0)));
            assert!(built.len() <= 1, "no frame builds more than one resting panel: {built:?}");
            rested += usize::from(built.is_empty());
        }
        assert!(rested >= 24, "{rested} of 30 frames built no panel");

        built(&mut harness, |_| {});
        let resting = drawing(&harness);
        assert!(all_shown(&built(&mut harness, |h| h.state_mut().panel_rest.wake())));
        let built_again = drawing(&harness);
        assert!(resting == built_again, "a resting panel draws what a built one draws");
    }

    /// A panel built for a rest stands where it stands built on its own, with the same widgets under the same ids
    #[test]
    fn resting_changes_no_place_and_no_id() {
        let mut harness = painting();
        let widgets = |harness: &Harness<'_, TextureCraftApp>| {
            let view = harness.state().viewport_rect;
            let widgets: Vec<_> = harness.ctx.viewport(|viewport| {
                let widgets = viewport.prev_pass.widgets.layers().flat_map(|(_, widgets)| widgets.iter());
                widgets
                    .filter(|widget| widget.sense.interactive() && !view.contains_rect(widget.rect))
                    .map(|widget| (widget.id, format!("{:?} {:?}", widget.rect, widget.sense)))
                    .collect()
            });
            widgets
        };
        let resting = widgets(&harness);
        let resting_drawing = drawing(&harness);

        let cook = stalled_cook(&harness);
        harness.state_mut().link_cooks.push(cook);
        assert!(all_shown(&built(&mut harness, |_| {})));
        harness.run_steps(1);
        let alone = widgets(&harness);

        let only = |a: &[(Id, String)], b: &[(Id, String)]| a.iter().filter(|widget| !b.contains(widget)).cloned().collect::<Vec<_>>();
        let (missing, added) = (only(&alone, &resting), only(&resting, &alone));
        assert!(missing.is_empty() && added.is_empty(), "only built: {missing:?}\nonly at rest: {added:?}");
        assert!(resting.len() > 30, "{} widgets", resting.len());
        assert!(resting_drawing == drawing(&harness), "the same drawing");
    }

    /// A cook that never finishes: a job that stays for the whole stroke
    fn stalled_cook(harness: &Harness<'_, TextureCraftApp>) -> crate::LinkCook {
        let session = &harness.state().session;
        let (project, mesh, layer) = (session.project_id, session.mesh_id, session.selected_layer().unwrap());
        crate::LinkCook { layer, project, mesh, size: 128, baked_inputs: Vec::new(), values: Default::default() }
    }

    /// The framework's audit builds each panel that would rest and panics where that differs from what the rest shows:
    /// its drawing, its widgets and its accessibility nodes
    #[test]
    fn a_resting_panel_shows_what_a_built_one_shows() {
        let mut harness = painting();
        let center = harness.state().viewport_rect.center();
        craft::ui::testing::audit_replays(&harness.ctx, true);

        for step in 0..20 {
            harness.hover_at(center + egui::vec2(step as f32, 0.0));
            harness.run_steps(1);
        }

        assert!(harness.state().session.stroke_active());
    }

    #[test]
    fn panels_are_built_in_every_frame_outside_a_stroke() {
        let mut harness = painting();
        let end = harness.state().viewport_rect.center() + egui::vec2(9.0, 0.0);

        assert!(all_shown(&built(&mut harness, |h| h.drop_at(end))), "the frame that ends the stroke");
        harness.run_steps(20);
        assert!(!harness.state().session.stroke_active());
        for _ in 0..3 {
            assert!(all_shown(&built(&mut harness, |_| {})));
        }
    }

    #[test]
    fn what_a_panel_may_show_wakes_it_during_a_stroke() {
        let key = |pressed| egui::Event::Key { key: egui::Key::F13, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
        let mut harness = painting();
        let mut wakes = |what: &str, act: &dyn Fn(&mut Harness<'_, TextureCraftApp>)| {
            let built = built(&mut harness, |h| act(h));
            assert!(all_shown(&built), "{what} built only {built:?}");
            assert!(harness.state().session.stroke_active(), "{what} keeps the stroke");
            // At rest again once it has settled
            assert!((0..200).any(|_| self::built(&mut harness, |_| {}).is_empty()), "{what} left the panels awake");
        };

        wakes("a key", &|h| h.event(key(true)));
        wakes("its release", &|h| h.event(key(false)));
        wakes("a document change", &|h| h.state_mut().session.mark_modified());
        wakes("a command", &|h| {
            h.state_mut().run("tool.brush", json!({"size": 3.0}));
        });
        wakes("a resize", &|h| {
            h.set_size(egui::vec2(1300.0, 850.0));
        });
        wakes("the theme", &|h| h.ctx.set_pixels_per_point(1.5));
    }

    #[test]
    fn only_requests_that_change_something_wake_the_panels() {
        let mut harness = painting();
        let ctx = harness.ctx.clone();
        let mut send = |method: &str, params: serde_json::Value| {
            let (request, _reply) = craft::automation::ControlRequest::new(method, params);
            built(&mut harness, |h| {
                crate::control::dispatch(h.state_mut(), &ctx, &request, &crate::control::Scope::Control { confined: false });
            })
        };

        for (method, params) in [("session.inspect", json!({})), ("command.run", json!({"id": "edit.history"}))] {
            let read = send(method, params);
            assert!(read.len() <= 1, "a script that polls leaves them at rest: {method} {read:?}");
        }
        assert!(all_shown(&send("command.run", json!({"id": "tool.brush", "params": {"size": 3.0}}))));
    }

    #[test]
    fn a_resting_panel_is_built_once_a_turn() {
        let mut harness = painting();
        let mut seen = Vec::new();
        for _ in 0..(LONGEST_REST / f64::from(STEP)) as usize + 2 {
            seen.extend(built(&mut harness, |_| {}));
        }
        assert!(all_shown(&seen), "{seen:?}");
    }

    #[test]
    fn a_job_that_reports_progress_keeps_the_panels_awake() {
        let mut harness = painting();
        assert!(built(&mut harness, |_| {}).len() <= 1);

        let cook = stalled_cook(&harness);
        harness.state_mut().link_cooks.push(cook);
        for _ in 0..3 {
            assert!(all_shown(&built(&mut harness, |_| {})));
        }
    }

    #[test]
    fn a_shown_histogram_is_kept_through_a_stroke() {
        let mut harness = painting();
        harness.state_mut().panel_rest.histogram = Some(Panel::Properties);
        let built = built(&mut harness, |_| {});
        assert!(built.contains(&Panel::Properties), "a panel with a histogram never rests");
        assert!(!built.contains(&Panel::Layers), "the others do");
    }

    #[test]
    fn the_pointer_over_a_resting_panel_wakes_it() {
        let mut harness = painting();
        let window = harness.ctx.content_rect();
        let over = egui::pos2(window.right() - 60.0, window.bottom() - 120.0);

        let built = built(&mut harness, |h| h.hover_at(over));

        assert!(!built.is_empty(), "the panel under the pointer is built");
        assert!(harness.state().session.stroke_active());
    }
}
