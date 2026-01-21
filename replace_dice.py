import re

with open('src/losses/functions.jl', 'r') as f:
    content = f.read()

pattern = re.compile(
    r'"""\s*dice_coeff_loss\(ŷ, y; smooth = 1\)[\s\S]*?end',
    re.DOTALL
)

replacement = r'''"""
    dice_coeff_loss(ŷ, y; smooth = 1, agg = mean)

Return a loss based on the dice coefficient.
Used in the [V-Net](https://arxiv.org/abs/1606.04797) image segmentation
architecture.
The dice coefficient is similar to the F1_score. Loss calculated as:

    1 - 2*sum(|ŷ .* y| + smooth) / (sum(ŷ.^2) + sum(y.^2) + smooth)

# Example
```jldoctest
julia> y_pred = [1.1, 2.1, 3.1];

julia> Flux.dice_coeff_loss(y_pred, 1:3)
0.000992391663909964

julia> 1 - Flux.dice_coeff_loss(y_pred, 1:3)  # ~ F1 score for image segmentation
0.99900760833609
```
"""
function dice_coeff_loss(ŷ, y; smooth = 1, agg = mean)
  s = ofeltype(ŷ, smooth)
  _check_sizes(ŷ, y)
  dims = 1:ndims(y)-1

  if isempty(dims)
    intersection = sum(y .* ŷ)
    union_parts = sum(y .^ 2) + sum(ŷ .^ 2)
  else
    intersection = sum(y .* ŷ, dims=dims)
    union_parts = sum(y .^ 2, dims=dims) .+ sum(ŷ .^ 2, dims=dims)
  end

  loss = 1 .- (2 .* intersection .+ s) ./ (union_parts .+ s)

  agg(loss)
end'''

new_content, count = pattern.subn(replacement, content)

if count == 0:
    # Fallback to a simpler pattern if the first one fails
    pattern = re.compile(
        r'function dice_coeff_loss\(ŷ, y; smooth = 1\)[\s\S]*?end',
        re.DOTALL
    )
    new_content, count = pattern.subn(replacement, content)

if count > 0:
    with open('src/losses/functions.jl', 'w') as f:
        f.write(new_content)
else:
    print("Could not find the function to replace.")
