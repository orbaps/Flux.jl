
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
