# Written with `|>`: evaluating it needs
# `extra-experimental-features = pipe-operators` (CI sets it).
{
  description = "holeinone: an O(1) offset sub-allocator";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts = {
      url = "github:hercules-ci/flake-parts";
      inputs.nixpkgs-lib.follows = "nixpkgs";
    };
    # Every .nix under nix/ is a flake-parts module.
    import-tree.url = "github:vic/import-tree";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # Cargo dependencies as derivations from Cargo.lock: checks run in the
    # sandbox without network.
    crane.url = "github:ipetkov/crane";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = inputs @ {flake-parts, ...}:
    flake-parts.lib.mkFlake {inherit inputs;} (inputs.import-tree ./nix);
}
