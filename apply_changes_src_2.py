
with open('src/losses/functions.jl', 'r') as f:
    content = f.read()

original_function = """\"\"\"
    tversky_loss(ŷ, y; beta = 0.7)

Return the [Tversky loss](https://arxiv.org/abs/1706.05721).
Used with imbalanced data to give more weight to false negatives.
Larger `β == beta` weigh recall more than precision (by placing more emphasis on false negatives).
Calculated as:

    1 - sum(|y .* ŷ| + 1) / (sum(y .* ŷ + (1 - β)*(1 .- y) .* ŷ + β*y .* (1 .- ŷ)) + 1)

\"\"\"
function tversky_loss(ŷ, y; beta::Real = 0.7, β = nothing)
  β = ofeltype(ŷ, beta)
  _check_sizes(ŷ, y)
  #TODO add agg
  num = sum(y .* ŷ) + 1
  den = sum(y .* ŷ + β * (1 .- y) .* ŷ + (1 - β) * y .* (1 .- ŷ)) + 1
  1 - num / den
end"""

replacement_function = r'''"""
    tversky_loss(ŷ, y; beta = 0.7, agg = mean)

Return the [Tversky loss](https://arxiv.org/abs/1706.05721).
Used with imbalanced data to give more weight to false negatives.
Larger `β == beta` weigh recall more than precision (by placing more emphasis on false negatives).
Calculated as:

    1 - sum(|y .* ŷ| + 1) / (sum(y .* ŷ + (1 - β)*(1 .- y) .* ŷ + β*y .* (1 .- ŷ)) + 1)

"""
function tversky_loss(ŷ, y; beta::Real = 0.7, β = nothing, agg = mean)
  β = ofeltype(ŷ, beta)
  _check_sizes(ŷ, y)

  dims = 1:ndims(y)-1

  if isempty(dims)
    num = sum(y .* ŷ) + 1
    den = sum(y .* ŷ + β * (1 .- y) .* ŷ + (1 - β) * y .* (1 .- ŷ)) + 1
  else
    num = sum(y .* ŷ, dims=dims) .+ 1
    den = sum(y .* ŷ + β * (1 .- y) .* ŷ + (1 - β) * y .* (1 .- ŷ), dims=dims) .+ 1
  end

  loss = 1 .- num ./ den

  agg(loss)
end'''

new_content = content.replace(original_function, replacement_function)

with open('src/losses/functions.jl', 'w') as f:
    f.write(new_content)
