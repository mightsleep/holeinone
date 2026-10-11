# Toolchains as per-system options: other modules read `config.rust.*`,
# nobody touches fenix directly. Nightly comes from the fenix lock (clippy
# and the nightly options in rustfmt.toml); the MSRV is a pinned channel.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
in {
  options.perSystem = mkPerSystemOption ({
    config,
    pkgs,
    system,
    ...
  }: let
    fenixPkgs = inputs.fenix.packages.${system};
    t = lib.types;
  in {
    options.rust = {
      nightly = lib.mkOption {
        type = t.package;
        description = "Nightly rustc, cargo, clippy, rustfmt, rust-src, rust-analyzer.";
      };
      bare = lib.mkOption {
        type = t.package;
        description = "Nightly rustc and cargo with core and alloc for x86_64-unknown-none: the no_std build.";
      };
      msrvVersion = lib.mkOption {
        type = t.str;
        default = "1.89.0";
        description = "Must match rust-version in Cargo.toml (hakmem 0.2 needs 1.89).";
      };
      craneLib = lib.mkOption {
        type = t.raw;
        description = "crane with the nightly toolchain.";
      };
      craneLibBare = lib.mkOption {
        type = t.raw;
        description = "crane with the bare-metal toolchain.";
      };
      craneLibMsrv = lib.mkOption {
        type = t.raw;
        description = "crane with the MSRV toolchain.";
      };
    };

    config.rust = let
      crane = toolchain: (inputs.crane.mkLib pkgs).overrideToolchain (_: toolchain);
    in {
      nightly = fenixPkgs.latest.withComponents ["rustc" "cargo" "clippy" "rustfmt" "rust-src" "rust-analyzer"];
      bare = fenixPkgs.combine [
        fenixPkgs.latest.rustc
        fenixPkgs.latest.cargo
        fenixPkgs.targets.x86_64-unknown-none.latest.rust-std
      ];
      craneLib = crane config.rust.nightly;
      craneLibBare = crane config.rust.bare;
      craneLibMsrv =
        crane
        (fenixPkgs.toolchainOf {
          channel = config.rust.msrvVersion;
          sha256 = "sha256-+9FmLhAOezBZCOziO0Qct1NOrfpjNsXxc/8I0c7BdKE=";
        })
        .minimalToolchain;
    };
  });
}
