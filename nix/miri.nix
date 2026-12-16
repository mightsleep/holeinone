# Miri verification (`nix run .#miri`). Runs as an app outside the sandbox
# because `cargo miri setup` builds a sysroot.
{lib, ...}: {
  perSystem = {
    config,
    pkgs,
    ...
  }: {
    apps.miri = {
      type = "app";
      meta.description = "Run Miri (-Zmiri-strict-provenance) over holeinone unit tests";
      program =
        pkgs.writeShellApplication {
          name = "holeinone-miri";
          runtimeInputs = [config.rust.miri pkgs.stdenv.cc];
          text = ''
            export MIRIFLAGS="''${MIRIFLAGS:--Zmiri-strict-provenance}"
            export PROPTEST_CASES="''${PROPTEST_CASES:-16}"
            cargo miri setup
            cargo miri test --lib --target-dir target/miri
          '';
        }
        |> lib.getExe;
    };
  };
}
