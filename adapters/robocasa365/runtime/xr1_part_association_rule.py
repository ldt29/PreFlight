"""Task-agnostic current-view association instruction, not an identity check."""

RULE = (
    '\nFunctional part association: When similar controls or parts are visible, identify the one visibly associated '
    'with the task-relevant object or support. In reason_evidence, cite the current-view physical relationship '
    'supporting that association and distinguish any visible sibling. A visible but unrelated sibling is not a '
    'substitute for a hidden required part; target_not_visible requires concrete current visibility evidence. '
    'This instruction does not verify identity or waive any host check.'
)
