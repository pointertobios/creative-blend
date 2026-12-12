use super::*;

#[test]
fn play_button_sits_inside_the_toolbar() {
    let toolbar = GuiRect::new(0.0, 30.0, 400.0, 40.0);
    let play = play_button_rect(toolbar);
    assert_eq!(play.width, PLAY_BUTTON_SIZE);
    assert_eq!(play.height, PLAY_BUTTON_SIZE);
    assert!(play.x >= toolbar.x);
    assert!(play.y >= toolbar.y);
    assert!(play.y + play.height <= toolbar.y + toolbar.height);
}
