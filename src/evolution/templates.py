"""
Structured VLM prompt templates for evolutionary operations.
"""

import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert at generating and refining prompts for text-to-image diffusion models. 
You will analyze images and evolve prompts to more accurately describe them.
Always output your final prompt wrapped in <prompt></prompt> tags.
Be specific, vivid, and accurate to what you observe in the image."""


# =============================================================================
# INITIAL PROMPT GENERATION
# =============================================================================

# Single prompt generation (used for batch/sequential methods)
INITIAL_GENERATION_PROMPT = """Generate a text-to-image prompt that accurately describes this image.

Follow these steps:
1. Identify the main subject(s) - what is the primary focus?
2. Describe the setting/environment - where is this taking place?
3. Note the composition - how are elements arranged? What perspective?
4. Capture the lighting - what is the light source, quality, mood?
5. Identify the style - is it photorealistic, artistic, rendered, etc.?
6. Add important details - colors, textures, atmosphere, any text visible

Combine these observations into a cohesive, detailed prompt.
Write a detailed, information-dense prompt of approximately 50 words. Include all important visual elements — do not omit key subjects, objects, or setting details.
Output only the final prompt wrapped in <prompt></prompt> tags."""


# Verbalized sampling: multiple diverse prompts with probabilities
INITIAL_GENERATION_VERBALIZED_PROMPT = """Generate {n} diverse text-to-image prompts that accurately describe this image.

For EACH prompt, follow these analysis steps:
1. Identify the main subject(s) - what is the primary focus?
2. Describe the setting/environment - where is this taking place?
3. Note the composition - how are elements arranged? What perspective?
4. Capture the lighting - what is the light source, quality, mood?
5. Identify the style - is it photorealistic, artistic, rendered, etc.?
6. Add important details - colors, textures, atmosphere, any text visible

Combine these observations into a cohesive, detailed prompt.
Each prompt should be approximately 50 words — detailed and information-dense. Include all important visual elements — do not omit key subjects, objects, or setting details.

Diversity requirements:
- Each prompt should emphasize DIFFERENT aspects or perspectives of the image
- Vary which details you prioritize (e.g., one focuses on subjects, another on atmosphere)
- Use different descriptive styles while maintaining accuracy
- Ensure genuine diversity, not just word substitutions

For each prompt, provide a probability (0-1) indicating how well it captures the image.
The probabilities should sum to approximately 1.0.

Output format (output ONLY the prompts, no other text):
<prompt probability="0.XX">detailed prompt text here</prompt>
<prompt probability="0.XX">detailed prompt text here</prompt>
...
"""


# =============================================================================
# GENETIC ALGORITHM OPERATORS
# =============================================================================

CROSSOVER_TEMPLATE = """Please follow these steps to generate a better prompt by combining two existing prompts.

Step 1 - Identify SHARED elements between the prompts (these are likely accurate, keep them):
Prompt 1: {prompt_1}
Prompt 2: {prompt_2}

Step 2 - Identify DIFFERENT elements between the two prompts.

Step 3 - Looking carefully at the image, determine which of the different elements more accurately describes what you see.

Step 4 - Combine the shared elements with the most accurate different elements into a single coherent prompt.

Step 5 - Ensure the final prompt flows naturally and maintains consistency.

Write a detailed, information-dense prompt of approximately 50 words. Include all important visual elements.
Output only the final combined prompt wrapped in <prompt></prompt> tags."""


MUTATION_TEMPLATE = """Please follow these steps to improve this prompt by introducing beneficial variations.

Current prompt to mutate: {prompt}

Step 1 - Evaluate accuracy: Compare each claim in the prompt against the image. Note any inaccuracies.

Step 2 - Identify gaps: What important visual elements are missing from the prompt?

Step 3 - Assess specificity: Which terms are too vague and could be more precise?

Step 4 - Consider alternatives: For key descriptive words, think of synonyms or more evocative alternatives that might better capture the image.

Step 5 - Apply mutations: Make 1-3 targeted changes that improve accuracy, add missing details, or enhance descriptions. Do not change elements that are already accurate.

Write a detailed, information-dense prompt of approximately 50 words. Include all important visual elements.
Output only the mutated prompt wrapped in <prompt></prompt> tags."""


# =============================================================================
# ITERATIVE-VLM REFINE OPERATOR (single-trajectory baseline)
# =============================================================================

REFINE_TEMPLATE = """Please refine the current prompt so that the next text-to-image rendering more closely reconstructs the TARGET image.

You are shown two images:
- The TARGET image (the image we want to reproduce).
- The CURRENT rendering produced by the prompt below.

Current prompt: {prompt}

Step 1 - Compare the current rendering to the target. Identify the most salient discrepancies — subjects, counts, spatial layout, colors, lighting, style, text content, camera framing, fine details.

Step 2 - Decide which discrepancies are likely caused by the prompt's wording (versus T2I-model stochasticity). Focus on those.

Step 3 - Rewrite the prompt to address those discrepancies. Keep aspects that already match. Replace vague terms with specific ones where it would help.

Step 4 - Ensure the result is self-contained natural English at approximately 50 words. Do not reference the previous attempt.

Write a detailed, information-dense prompt of approximately 50 words. Include all important visual elements.
Output only the refined prompt wrapped in <prompt></prompt> tags."""


# =============================================================================
# DIFFERENTIAL EVOLUTION OPERATORS
# =============================================================================

DE_TEMPLATE = """Please follow these steps to generate a better prompt using differential evolution.

Step 1 - Identify the DIFFERENT parts between Prompt A and Prompt B:
Prompt A: {prompt_a}
Prompt B: {prompt_b}

List the specific differences (words, phrases, descriptions that differ).

Step 2 - Evaluate differences: Looking at the image, determine which version of each difference is more accurate or descriptive.

Step 3 - Apply to base: Take Prompt C as your base and selectively incorporate the better differences from Step 2:
Prompt C (base): {prompt_c}

Step 4 - Refine: Ensure the result is coherent and grammatically correct. Adjust phrasing as needed while preserving meaning.

Write a detailed, information-dense prompt of approximately 50 words. Include all important visual elements.
Output only the final prompt wrapped in <prompt></prompt> tags."""


# =============================================================================
# VERBALIZED BATCH OPERATORS
# =============================================================================

CROSSOVER_VERBALIZED_TEMPLATE = """Please create {n} new prompts by combining the base prompt with each partner prompt below. Look carefully at the image while combining.

Base prompt: {base_prompt}

{partners_section}

For EACH partner, follow these steps:
1. Identify SHARED elements between the base and the partner (these are likely accurate, keep them)
2. Identify DIFFERENT elements
3. Looking at the image, select the more accurate elements from each
4. Combine into a single coherent prompt

Each result should be approximately 50 words — detailed and information-dense. Include all important visual elements.
Each crossover should produce a distinct result reflecting its unique partner combination.

For each result, provide a probability (0-1) indicating how well it captures the image.
The probabilities should sum to approximately 1.0.

Output format (output ONLY the prompts, no other text):
<prompt probability="0.XX">crossover result here</prompt>
<prompt probability="0.XX">crossover result here</prompt>
..."""


MUTATION_VERBALIZED_TEMPLATE = """Please create {n} improved variations of this prompt by introducing different beneficial changes. Look carefully at the image while mutating.

Current prompt: {prompt}

For EACH variation, follow these steps:
1. Evaluate accuracy: Compare each claim in the prompt against the image. Note any inaccuracies.
2. Identify gaps: What important visual elements are missing from the prompt?
3. Assess specificity: Which terms are too vague and could be more precise?
4. Apply 1-3 targeted changes that improve accuracy, add missing details, or enhance descriptions. Do not change elements that are already accurate.

Diversity requirements:
- Each variation should make DIFFERENT changes to the original
- Vary which aspects you modify (subjects, lighting, composition, style, colors, etc.)
- Some variations should make small focused tweaks, others broader changes
- Ensure genuine diversity, not just word substitutions

Each result should be approximately 50 words — detailed and information-dense. Include all important visual elements.

For each variation, provide a probability (0-1) indicating how well it captures the image.
The probabilities should sum to approximately 1.0.

Output format (output ONLY the prompts, no other text):
<prompt probability="0.XX">mutated prompt here</prompt>
<prompt probability="0.XX">mutated prompt here</prompt>
..."""


# =============================================================================
# MINIMAL TEMPLATES (task-only, no reasoning scaffolding)
# =============================================================================

MINIMAL_SYSTEM_PROMPT = """Generate text-to-image prompts based on images. Output each prompt in <prompt></prompt> tags."""

MINIMAL_INITIAL_GENERATION_PROMPT = """Generate a text-to-image prompt that accurately describes this image.
Write approximately 50 words.
Output only the prompt in <prompt></prompt> tags."""

MINIMAL_INITIAL_GENERATION_VERBALIZED_PROMPT = """Generate {n} diverse text-to-image prompts that describe this image.
Each prompt should be approximately 50 words.

For each prompt, provide a probability (0-1) reflecting how well it captures the image. Probabilities should sum to approximately 1.0.

Output format:
<prompt probability="0.XX">prompt text</prompt>"""

MINIMAL_CROSSOVER_TEMPLATE = """Combine these two prompts into a single better prompt that more accurately describes the image.

Prompt 1: {prompt_1}
Prompt 2: {prompt_2}

Write approximately 50 words.
Output only the result in <prompt></prompt> tags."""

MINIMAL_MUTATION_TEMPLATE = """Improve this prompt so it more accurately describes the image.

Current prompt: {prompt}

Write approximately 50 words.
Output only the improved prompt in <prompt></prompt> tags."""

MINIMAL_REFINE_TEMPLATE = """Refine the current prompt so the next text-to-image rendering more closely reproduces the target image. You are shown the target image and the current rendering.

Current prompt: {prompt}

Write approximately 50 words.
Output only the refined prompt in <prompt></prompt> tags."""

MINIMAL_DE_TEMPLATE = """Given the differences between Prompt A and Prompt B, apply the more accurate differences to Prompt C to create a better prompt matching the image.

Prompt A: {prompt_a}
Prompt B: {prompt_b}
Prompt C (base): {prompt_c}

Write approximately 50 words.
Output only the result in <prompt></prompt> tags."""

MINIMAL_CROSSOVER_VERBALIZED_TEMPLATE = """Combine the base prompt with each partner prompt below to create {n} new prompts that more accurately describe the image.

Base prompt: {base_prompt}

{partners_section}

Each result should be approximately 50 words.
For each, provide a probability (0-1) reflecting image accuracy.

Output format:
<prompt probability="0.XX">result</prompt>"""

MINIMAL_MUTATION_VERBALIZED_TEMPLATE = """Create {n} improved variations of this prompt, each making different changes to better match the image.

Current prompt: {prompt}

Each variation should be approximately 50 words.
For each, provide a probability (0-1) reflecting image accuracy.

Output format:
<prompt probability="0.XX">variation</prompt>"""


# =============================================================================
# REASONING EXPORT SUPPORT
# =============================================================================

# Token budget added per operation when reasoning export is enabled
REASONING_TOKEN_BUDGET = 150

# Addendum appended to single crossover/mutation templates
_REASONING_SINGLE_ADDENDUM = """
After the <prompt> tags, briefly explain your reasoning in <reasoning></reasoning> tags. What key observations about the image drove your choices?"""

# Full reasoning variant of verbalized init (structured) — replaces output format
INITIAL_GENERATION_VERBALIZED_REASONING_PROMPT = """Generate {n} diverse text-to-image prompts that accurately describe this image.

For EACH prompt, follow these analysis steps:
1. Identify the main subject(s) - what is the primary focus?
2. Describe the setting/environment - where is this taking place?
3. Note the composition - how are elements arranged? What perspective?
4. Capture the lighting - what is the light source, quality, mood?
5. Identify the style - is it photorealistic, artistic, rendered, etc.?
6. Add important details - colors, textures, atmosphere, any text visible

Combine these observations into a cohesive, detailed prompt.
Each prompt should be approximately 50 words — detailed and information-dense. Include all important visual elements — do not omit key subjects, objects, or setting details.

Diversity requirements:
- Each prompt should emphasize DIFFERENT aspects or perspectives of the image
- Vary which details you prioritize (e.g., one focuses on subjects, another on atmosphere)
- Use different descriptive styles while maintaining accuracy
- Ensure genuine diversity, not just word substitutions

For each prompt, provide a probability (0-1) indicating how well it captures the image.
The probabilities should sum to approximately 1.0.

Output format (output ONLY the prompts and reasoning, no other text):
<prompt probability="0.XX">detailed prompt text here</prompt>
<reasoning>brief explanation of what aspects you focused on and why</reasoning>
<prompt probability="0.XX">detailed prompt text here</prompt>
<reasoning>brief explanation of what aspects you focused on and why</reasoning>
..."""

# Full reasoning variant of verbalized init (minimal)
MINIMAL_INITIAL_GENERATION_VERBALIZED_REASONING_PROMPT = """Generate {n} diverse text-to-image prompts that describe this image.
Each prompt should be approximately 50 words.

For each prompt, provide a probability (0-1) reflecting how well it captures the image. Probabilities should sum to approximately 1.0.

Output format:
<prompt probability="0.XX">prompt text</prompt>
<reasoning>brief explanation</reasoning>"""


# =============================================================================
# TEMPLATE SELECTION
# =============================================================================

_STRUCTURED_TEMPLATES = {
    "system": SYSTEM_PROMPT,
    "initial_generation": INITIAL_GENERATION_PROMPT,
    "initial_generation_verbalized": INITIAL_GENERATION_VERBALIZED_PROMPT,
    "crossover": CROSSOVER_TEMPLATE,
    "mutation": MUTATION_TEMPLATE,
    "refine": REFINE_TEMPLATE,
    "de": DE_TEMPLATE,
    "crossover_verbalized": CROSSOVER_VERBALIZED_TEMPLATE,
    "mutation_verbalized": MUTATION_VERBALIZED_TEMPLATE,
}

_MINIMAL_TEMPLATES = {
    "system": MINIMAL_SYSTEM_PROMPT,
    "initial_generation": MINIMAL_INITIAL_GENERATION_PROMPT,
    "initial_generation_verbalized": MINIMAL_INITIAL_GENERATION_VERBALIZED_PROMPT,
    "crossover": MINIMAL_CROSSOVER_TEMPLATE,
    "mutation": MINIMAL_MUTATION_TEMPLATE,
    "refine": MINIMAL_REFINE_TEMPLATE,
    "de": MINIMAL_DE_TEMPLATE,
    "crossover_verbalized": MINIMAL_CROSSOVER_VERBALIZED_TEMPLATE,
    "mutation_verbalized": MINIMAL_MUTATION_VERBALIZED_TEMPLATE,
}


def get_templates(mode: str = "structured", reasoning: bool = False) -> dict[str, str]:
    """Return the template set for the given mode.

    Args:
        mode: "structured" (step-by-step reasoning) or "minimal" (task-only)
        reasoning: If True, modify templates to request <reasoning> tags

    Returns:
        Dictionary mapping template names to template strings
    """
    if mode == "minimal":
        templates = _MINIMAL_TEMPLATES
    elif mode == "structured":
        templates = _STRUCTURED_TEMPLATES
    else:
        raise ValueError(f"Unknown template mode: {mode!r}. Use 'structured' or 'minimal'.")

    if not reasoning:
        return templates

    # Shallow copy so we don't mutate the originals
    templates = dict(templates)

    # Swap in reasoning-aware verbalized init template
    if mode == "structured":
        templates["initial_generation_verbalized"] = INITIAL_GENERATION_VERBALIZED_REASONING_PROMPT
    else:
        templates["initial_generation_verbalized"] = MINIMAL_INITIAL_GENERATION_VERBALIZED_REASONING_PROMPT

    # Append reasoning instruction to single crossover and mutation
    templates["crossover"] = templates["crossover"] + _REASONING_SINGLE_ADDENDUM
    templates["mutation"] = templates["mutation"] + _REASONING_SINGLE_ADDENDUM

    return templates


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def _clean_prompt_text(text: str) -> str:
    """Remove artefacts that VLMs sometimes echo into prompt text.

    Strips trailing word-count echoes like "50 words." or "47 words"
    that appear when the model repeats the length instruction.
    """
    import re

    return re.sub(r"\s*\d+\s*words\.?\s*$", "", text).strip()


# Phrases that indicate reasoning/thinking content leaked into prompt text.
# Thinking VLMs sometimes emit chain-of-thought inside <prompt> tags.
_REASONING_LEAK_PATTERNS = [
    r"^(?:ok(?:ay)?|alright|so|well|let me|first)\s*[,.]?\s*i\s+(?:need|want|should|will|have|'ll)\s+(?:to\s+)?(?:compare|analyze|look|examine|check|identify|evaluate|think)\b",
    r"^(?:let me|i(?:'ll| will| need to| should))\s+(?:compare|analyze|look|examine|check|identify|evaluate|think)\b",
    r"^(?:both|the two|these)\s+(?:prompts?|descriptions?)\s+(?:mention|describe|share|have|include|contain)\b",
    r"^(?:looking (?:at|for)|comparing|analyzing|examining)\s+(?:the|both|these|differences|similarities)\b",
    r"^tags\s*\.\s*",
    r"^(?:step \d|first|second|third)\s*[,.:]\s*(?:i need|let me|identify|compare|look)\b",
]


def _has_reasoning_leak(text: str) -> bool:
    """Detect if text contains leaked reasoning/thinking content.

    Thinking VLMs sometimes output chain-of-thought directly inside
    <prompt> tags instead of (or in addition to) <think> blocks.
    """
    import re

    lower = text.lower().strip()
    return any(re.search(p, lower) for p in _REASONING_LEAK_PATTERNS)


def extract_prompt(response: str) -> str:
    """Extract prompt from <prompt></prompt> tags.

    Handles edge cases from truncated VLM responses:
    - Complete tags: <prompt>content</prompt>
    - Missing closing tag: <prompt>content
    - Partial closing tag: <prompt>content</  or <prompt>content</pro

    Also handles thinking VLM reasoning leaks: if multiple <prompt>
    tags are found, prefers the one without leaked reasoning content.
    """
    import re

    # First try: all complete tags — pick the best one
    matches = re.findall(r"<prompt>(.*?)</prompt>", response, re.DOTALL)
    if matches:
        candidates = [_clean_prompt_text(m.strip()) for m in matches]
        candidates = [c for c in candidates if c]  # filter empty
        if candidates:
            # Prefer candidates without reasoning leaks
            clean = [c for c in candidates if not _has_reasoning_leak(c)]
            if clean:
                return clean[0]
            # All have leaks — log and return last (most likely the actual prompt)
            logger.warning("Reasoning leak detected in extracted prompt")
            return candidates[-1]

    # Second try: opening tag with missing or partial closing tag
    # Match <prompt> followed by content, optionally ending with partial </prompt>
    match = re.search(
        r"<prompt>(.+?)(?:</?(?:p(?:r(?:o(?:m(?:p(?:t>?)?)?)?)?)?)?)?$",
        response,
        re.DOTALL,
    )
    if match:
        content = match.group(1).strip()
        if content:
            return _clean_prompt_text(content)

    # Fallback: return the whole response stripped
    return _clean_prompt_text(response.strip())


def extract_reasoning(response: str) -> str:
    """Extract reasoning from <reasoning></reasoning> tags.

    Returns the first reasoning block found, or empty string.
    """
    import re

    match = re.search(r"<reasoning>(.*?)</reasoning>", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_all_reasoning(response: str) -> list[str]:
    """Extract all reasoning blocks from verbalized output.

    Returns a list of reasoning strings, one per <reasoning> block.
    """
    import re

    matches = re.findall(r"<reasoning>(.*?)</reasoning>", response, re.DOTALL)
    return [m.strip() for m in matches]


def extract_prompts_with_probs(response: str) -> list[tuple[str, float]]:
    """Extract prompts with probabilities from verbalized sampling output.

    Handles format: <prompt probability="0.XX">content</prompt>

    Returns:
        List of (prompt_text, probability) tuples
    """
    import re

    # Match <prompt probability="X.XX">content</prompt>
    pattern = r'<prompt\s+probability=["\']?([\d.]+)["\']?>(.*?)</prompt>'
    matches = re.findall(pattern, response, re.DOTALL)

    if matches:
        results = [
            (_clean_prompt_text(text.strip()), float(prob)) for prob, text in matches
        ]
        # Filter out prompts with leaked reasoning content
        clean = [(t, p) for t, p in results if not _has_reasoning_leak(t)]
        if clean:
            return clean
        # All have leaks — log warning but return them anyway
        logger.warning("Reasoning leak detected in extracted prompts with probs")
        return results

    # Fallback: try standard extract_prompt and return with prob=1.0
    standard = extract_prompt(response)
    if standard:
        return [(standard, 1.0)]

    return []
