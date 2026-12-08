def earlier_frame(state, step):
    if state.get('anchor_step') == step:
        image = state.get('review_previous_rgb')
        pixel = state.get('review_previous_pixel')
        if image is None or pixel is None:
            raise ValueError('previous frame unavailable after anchor reset')
        return image, pixel, 'previous_after_anchor_reset'
    return state['anchor_rgb'], state.get('anchor_pixel'), 'anchor'
