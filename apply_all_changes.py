
with open('src/losses/functions.jl', 'r') as f:
    content = f.read()

original_dice = """\"\"\"
    dice_coeff_loss(ŷ, y; smooth = 1)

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
\"\"\"
function dice_coeff_loss(ŷ, y; smooth = 1)
  s = ofeltype(ŷ, smooth)
  _check_sizes(ŷ, y)
  # TODO add agg
  1 - (2 * sum(y .* ŷ) + s) / (sum(y .^ 2) + sum(ŷ .^ 2) + s)
end"""

replacement_dice = r'''"""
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

original_tversky = """\"\"\"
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

replacement_tversky = r'''"""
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

new_content = content.replace(original_dice, replacement_dice)
new_content = new_content.replace(original_tversky, replacement_tversky)

with open('src/losses/functions.jl', 'w') as f:
    f.write(new_content)

with open('test/losses.jl', 'r') as f:
    content = f.read()

original_tests = """@testset "dice_coeff_loss" begin
  @test Flux.dice_coeff_loss(ŷ, y) ≈ 0.2799999999999999
  @test Flux.dice_coeff_loss(y, y) ≈ 0.0
end

@testset "tversky_loss" begin
  @test Flux.tversky_loss(ŷ, y) ≈ -0.06772009029345383
  @test Flux.tversky_loss(ŷ, y, beta=0.8) ≈ -0.09490740740740744
  @test Flux.tversky_loss(y, y) ≈ -0.5576923076923075
end"""

replacement_tests = r'''@testset "dice_coeff_loss" begin
  @test Flux.dice_coeff_loss(ŷ, y) ≈ 0.2799999999999999
  @test Flux.dice_coeff_loss(y, y) ≈ 0.0

  y = reshape([1.0 0.5 0.3 2.4], 2, 2, 1)
  ŷ = reshape([0 1.4 0.5 1.2], 2, 2, 1)
  @test Flux.dice_coeff_loss(ŷ, y; agg=sum) ≈ Flux.dice_coeff_loss(y, y)
  @test Flux.dice_coeff_loss(y, y) ≈ 0.0
end

@testset "tversky_loss" begin
  @test Flux.tversky_loss(ŷ, y) ≈ -0.06772009029345383
  @test Flux.tversky_loss(ŷ, y, beta=0.8) ≈ -0.09490740740740744
  @test Flux.tversky_loss(y, y) ≈ -0.5576923076923075

  y = reshape([1.0 0.5 0.3 2.4], 2, 2, 1)
  ŷ = reshape([0 1.4 0.5 1.2], 2, 2, 1)
  @test Flux.tversky_loss(ŷ, y; agg=sum) ≈ Flux.tversky_loss(y, y)
  @test Flux.tversky_loss(y, y) ≈ -0.5576923076923075
end'''

new_content = content.replace(original_tests, replacement_tests)

with open('test/losses.jl', 'w') as f:
    f.write(new_content)
