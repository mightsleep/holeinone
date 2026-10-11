# `nix flake check` is the whole CI: tests (unit, proptest invariants,
# doctests), clippy and rustdoc with warnings as errors, the library at the
# MSRV, and a build for a target without std. Formatting is the treefmt
# check from nix/treefmt.nix.
{
  perSystem = {config, ...}: let
    inherit (config.rust) craneLib craneLibBare craneLibMsrv;
    src = craneLib.cleanCargoSource ./..;
    common = {
      inherit src;
      strictDeps = true;
    };
    cargoArtifacts = craneLib.buildDepsOnly common;
    withDeps = common // {inherit cargoArtifacts;};
  in {
    packages.default = craneLib.buildPackage (withDeps // {doCheck = false;});

    checks = {
      test = craneLib.cargoTest withDeps;
      clippy = craneLib.cargoClippy (withDeps // {cargoClippyExtraArgs = "--all-targets -- -D warnings";});
      doc = craneLib.cargoDoc (withDeps
        // {
          cargoDocExtraArgs = "--no-deps";
          RUSTDOCFLAGS = "-D warnings";
        });
      # The library only: dev-dependencies (criterion) may need a newer
      # compiler than users of the crate do.
      msrv = craneLibMsrv.cargoBuild (common
        // {
          cargoArtifacts = null;
          cargoExtraArgs = "--lib --locked";
        });
      # `#![no_std]` holds only if nothing pulls std in: core and alloc
      # are all this target has.
      no-std = craneLibBare.mkCargoDerivation (common
        // {
          pname = "holeinone-no-std";
          version = "0";
          cargoArtifacts = null;
          buildPhaseCargoCommand = "cargo build --lib --release --locked --target x86_64-unknown-none";
          installPhaseCommand = "mkdir -p $out";
          doCheck = false;
        });
    };
  };
}
